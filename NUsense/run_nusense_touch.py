#!/usr/bin/env python3
"""Run the NU sense touch sweep: visit each pose, press, photograph, retract.

HOW THIS DIFFERS FROM THE OTHER TWO RUNNERS
  xela_fixed_depth.py   the sensor decides when contact happened and the
                        press stops a set depth past it. Python is in the
                        loop at 60 Hz and can abort.
  run_side_strip_poses  streams the whole sweep as one URScript program and
                        exits. Nothing can abort it but the e-stop.
  this file             position controlled like the ATI sweep - the camera
                        cannot stop a press - but Python STAYS in the loop,
                        one pose at a time, so Ctrl-C still ends the run
                        between touches and the data written so far is kept.

THE PRESS IS BLIND. SAY IT OUT LOUD.
There is no force and no contact signal. Each press drives to a Cartesian
point computed from the ICP calibration. If the phantom has moved since
that calibration, every touch is wrong by the same amount and nothing in
this program will notice. The guards that do exist are geometric and all run
BEFORE the arm moves: reachability, joint limits, cable wind-up, pad-edge
clearance over the holder, and press depth against the phantom's local
radius (those last two live in make_nusense_poses.py).

PER TOUCH
  transit   lift, swing at altitude, descend, then move in along the press
            axis so the pad arrives square to the surface
  settle    SETTLE_S, then the REFERENCE still of the undeformed grid
  press     movel to the press pose - a fixed depth past the surface
  hold      DWELL_S, and the MEASUREMENT still at full depth
  retract   back out to the hover pose

OUTPUT (NUsense/data/<specimen>/)
  trajectory.csv   pose and phase at ~60 Hz for the whole run
  summary.csv      one row per touch, with the paths of its two stills
  frames.csv       every frame and still, with timestamps to join on
  clips/, stills/

Usage:
    python3 NUsense/run_nusense_touch.py --check
    python3 NUsense/run_nusense_touch.py --dry-run
    python3 NUsense/run_nusense_touch.py --limit 1      # one touch first
    python3 NUsense/run_nusense_touch.py
"""

import argparse
import csv
import os
import socket
import sys
import time

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "Xela_sensor", "palpation"))

import paths
from pose_utils import (rotvec_to_matrix, pose_str, ur5_ik_near, ur5_fk,
                        UR5_IK_SEED,
                        A_approach_real, V_approach_real,
                        apex_start_tcp_pose, START_CLEARANCE_M,
                        NUSENSE_START_POSE_ROTVEC, NUSENSE_DEFAULT_TCP)
# Generic robot plumbing, borrowed rather than copied. None of it is
# XELA-specific: it is the realtime pose reader and the URScript senders that
# every branch needs. Copying it would mean two places to fix when a new
# controller generation shows up with a different realtime packet layout.
from xela_palpation import (RobotPoseReader, send_movel, wait_until_settled,
                            sleep_polling, emergency_stop, select_host,
                            ROBOT_CMD_PORT, SEND_SLEEP_S, SETTLE_SPEED_MS,
                            LOG_HZ)
import nusense_config as cfg
import collision
from pose_utils import _ur5_dh
from camera import NuSenseCamera

ARRIVE_TOL_M = 0.002
ARRIVE_HOLD_S = 0.3
TRANSIT_TIMEOUT_S = 45.0
# The pad must start clear of the phantom. Checked against the calibrated
# apex before the first move, so a run cannot begin with the arm parked
# somewhere the lift-and-swing was never checked from.
START_CLEARANCE_MM = 30.0


class TransitFailed(RuntimeError):
    """The arm never arrived where the next touch starts."""


def nusense_start_pose():
    """Where execution/start_pose.py leaves the arm when 'nusense' is chosen.

    The pad ends 30 mm above the calibrated apex. Also where this run puts
    the arm back when it finishes: a sweep that ends on its last hover
    leaves the pad a few mm off the phantom, which is a poor place to park
    and a worse place to start the next thing from.
    """
    return np.asarray(apex_start_tcp_pose(
        clearance_m=START_CLEARANCE_M, rotvec=NUSENSE_START_POSE_ROTVEC,
        default_tcp=NUSENSE_DEFAULT_TCP, use_csv=False), dtype=float)


# The cone-independent waypoint execution/home_start.py goes through. Going
# home the same way the arm came out means the sweep ends in exactly the
# state home_start.py would leave it, ready for the next phantom.
PRE_POSE_Q = [-1.57, -1.57, -1.57, -1.57, 1.57, -1.57]


def return_to_start(host, reader, poll):
    """Lift clear, pass through the pre-pose, then park on the start pose.

    This exists because of a real failure: running execution/start_pose.py
    straight after a sweep, with the arm still on its last low hover, raised
    "position close to joint limit". start_pose.py is a single movel, so the
    controller has to find an arm configuration for a long straight line
    starting from a low, tilted pose - and near the limits is where it ends up.

    home_start.py never hits that because it goes through the pre-pose in
    JOINT space first. This does the same, plus a lift in front, so the
    straight line up out of the phantom happens before any reconfiguration:

        movel straight up   - get the pad clear of the phantom
        movej to pre-pose   - reconfigure in joint space, nowhere near it
        movel to start pose - the same final leg home_start.py runs

    After this the arm is parked where the next run expects to start from,
    so a phantom can be swapped and the next sweep launched without going
    near start_pose.py at all.
    """
    here, _ = reader.latest()
    if here is None:
        return False
    start = nusense_start_pose()
    up = lifted(np.array(here, float), cfg.STRIP_CHANGE_LIFT_M)
    script = ("def goback():\n"
              f"  movel(p[{pose_str(up)}], a={A_approach_real}, "
              f"v={V_approach_real})\n"
              f"  movej([{pose_str(PRE_POSE_Q)}], a={cfg.A_REAL}, "
              f"v={cfg.V_REAL})\n"
              f"  movel(p[{pose_str(start)}], a={A_approach_real}, "
              f"v={V_approach_real})\n"
              "end\ngoback()\n")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect((host, ROBOT_CMD_PORT))
    s.sendall(script.encode("ascii"))
    sleep_polling(SEND_SLEEP_S, poll)
    s.close()
    return wait_arrived(reader, start, poll, timeout=30.0)


# --------------------------------------------------------------------------- #
#                                   MOTION                                    #
# --------------------------------------------------------------------------- #

def lifted(p, dz):
    p = np.array(p, dtype=float).copy()
    p[2] += dz
    return p


def send_transit(host, here, lift, hover, standoff, q_top, poll):
    """Up, swing at altitude, down onto the stand-off, then in along the
    press axis - as ONE controller program.

    Sent as one program so the controller sequences the moves itself. Sending
    them one at a time would mean guessing when each had finished, and a
    program streamed to 30002 REPLACES whatever is running - so a guess that
    is too early cuts the previous move short.

    Why the detour instead of a straight move to the hover: a movej is a
    straight line in JOINT space, which is a curve in real space, and it
    bulges. With a pad this large overhanging the phantom on every side,
    that bulge is what hits something. So the joint-space motion is done at
    altitude, and the only moves near the surface are straight lines.

    The altitude leg is a movej to a PRE-SOLVED joint target, not a movel.
    A movel across 72 degrees of azimuth is a long straight line with a large
    orientation change, and it leaves the controller to pick the arm
    configuration - which is how "position close to joint limit" happens
    mid-sweep. q_top was solved offline and limit-checked, so commanding it
    directly means the arm runs the configuration that was checked.
    """
    up = lifted(here, lift)
    legs = [f"  movel(p[{pose_str(up)}], a={A_approach_real}, v={V_approach_real})\n",
            f"  movej([{pose_str(q_top)}], a={cfg.A_REAL}, v={cfg.V_REAL})\n",
            f"  movel(p[{pose_str(standoff)}], a={A_approach_real}, v={V_approach_real})\n",
            f"  movel(p[{pose_str(hover)}], a={A_approach_real}, v={V_approach_real})\n"]
    # NB: no leading underscore in the name - the CB2 PolyScope 1.x parser
    # silently rejects identifiers like `_transit` and the program never runs.
    script = "def transit():\n" + "".join(legs) + "end\ntransit()\n"
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect((host, ROBOT_CMD_PORT))
    s.sendall(script.encode("ascii"))
    sleep_polling(SEND_SLEEP_S, poll)
    s.close()


def wait_arrived(reader, target, poll, timeout=TRANSIT_TIMEOUT_S):
    """Block until the TCP reaches `target` and stays still there.

    Arrival requires the arm to have been AWAY from the target first,
    otherwise a move that starts on top of its own target would 'arrive'
    before it had begun.
    """
    t0 = time.time()
    left = False
    still_since = None
    while time.time() - t0 < timeout:
        poll()
        pose, speed = reader.latest()
        if pose is not None:
            d = float(np.linalg.norm(np.array(pose[:3]) - target[:3]))
            if d > 0.010:
                left = True
            if (left and d <= ARRIVE_TOL_M and speed is not None
                    and speed <= SETTLE_SPEED_MS):
                if still_since is None:
                    still_since = time.time()
                elif time.time() - still_since >= ARRIVE_HOLD_S:
                    return True
            else:
                still_since = None
        time.sleep(1.0 / LOG_HZ)
    return False


# --------------------------------------------------------------------------- #
#                                  RECORDING                                  #
# --------------------------------------------------------------------------- #

TRAJ_HEAD = ["t", "touch", "strip", "point", "phase",
             "px", "py", "pz", "rx", "ry", "rz", "speed"]
SUMMARY_HEAD = ["touch", "strip", "point", "strip_angle_deg", "height_frac",
                "local_radius_mm", "press_depth_mm", "reason",
                "reached_depth_mm", "contact_x", "contact_y", "contact_z",
                "press_x", "press_y", "press_z", "rx", "ry", "rz",
                "ref_image", "press_image", "clip"]


class Trace:
    """Pose log at ~60 Hz. No sensor channel: the camera writes its own."""

    def __init__(self, reader, rows):
        self.reader, self.rows = reader, rows
        self.touch = 0
        self.strip = 0
        self.point = 0
        self.phase = "init"

    def log(self):
        pose, speed = self.reader.latest()
        if pose is None:
            return
        self.rows.append([f"{time.time():.6f}", self.touch, self.strip,
                          self.point, self.phase]
                         + [f"{v:.6f}" for v in pose]
                         + [f"{speed:.6f}"])


# --------------------------------------------------------------------------- #
#                                  PLANNING                                   #
# --------------------------------------------------------------------------- #

def plan(poses):
    """Solve every joint target offline; mark poses that cannot be run."""
    seed = UR5_IK_SEED
    steps = []
    prev_strip = None
    for i, (_, row) in enumerate(poses.iterrows()):
        hover = np.array([row["approach_x"], row["approach_y"],
                          row["approach_z"], row["approach_rx"],
                          row["approach_ry"], row["approach_rz"]], float)
        press = np.array([row["press_x"], row["press_y"], row["press_z"],
                          row["press_rx"], row["press_ry"],
                          row["press_rz"]], float)
        strip = int(row["strip"])
        step = {"i": i, "row": row, "hover": hover, "press": press,
                "strip": strip, "ok": False}
        steps.append(step)

        # The generator already chose this pose's arm configuration and
        # wrote it to q1..q6. Use it rather than solving again: a pose on the
        # boundary between the two wrist branches is bistable, and re-solving
        # can land on the branch that was NOT checked - see the flip_wrist
        # docstring in make_nusense_poses.py.
        if all(f"q{j+1}" in row.index for j in range(6)) and not any(
                pd.isna(row[f"q{j+1}"]) for j in range(6)):
            q_hover = np.array([float(row[f"q{j+1}"]) for j in range(6)])
            # Trust but verify: a hand-edited or stale file would otherwise
            # command joints that do not put the pad where the row says.
            err = float(np.linalg.norm(ur5_fk(q_hover)[:3, 3] - hover[:3]))
            if err > 0.002:
                step["why"] = (f"q1..q6 disagree with the pose by "
                               f"{err*1000:.1f} mm - regenerate the grid")
                continue
            ok = True
        else:
            q_hover, ok = ur5_ik_near(hover, seed)
        if not ok:
            step["why"] = "no IK at the hover"
            continue
        q_press, ok_p = ur5_ik_near(press, q_hover)
        if not ok_p:
            step["why"] = "no IK at full press depth"
            continue
        lift = (cfg.STRIP_CHANGE_LIFT_M if prev_strip is None or strip != prev_strip
                else cfg.TRANSIT_LIFT_M)
        # Stand-off: back off along this pose's own press axis, so the final
        # leg comes in square to the surface instead of dropping onto it.
        z_axis = rotvec_to_matrix(hover[3:])[:, 2]
        standoff = np.concatenate([hover[:3] - cfg.APPROACH_STANDOFF_MM / 1000.0
                                   * z_axis, hover[3:]])
        q_top, ok_t = ur5_ik_near(lifted(standoff, lift), q_hover)
        if not ok_t:
            step["why"] = f"no IK {lift*1000:.0f} mm above the stand-off"
            continue
        seed = q_hover
        prev_strip = strip
        step.update(ok=True, lift=lift, standoff=standoff,
                    q_hover=q_hover, q_press=q_press, q_top=q_top)
    return steps


def check(steps, poses):
    """Report, and say whether this grid may run."""
    bad = [s for s in steps if not s["ok"]]
    qs = np.array([np.degrees(s["q_hover"]) for s in steps if s["ok"]])
    qp = np.array([np.degrees(s["q_press"]) for s in steps if s["ok"]])
    print(f"\nreachability over {len(steps)} touch(es):")
    print(f"  unsolvable                 : {len(bad)}")
    for s in bad:
        print(f"      touch {s['i']+1}: {s['why']}")
    if len(qs):
        allq = np.vstack([qs, qp])
        # J1-J5 are shown wrapped into (-180, 180]: ur5_ik_near expresses a
        # solution as whatever 360-equivalent sits nearest its seed, so a
        # chained solve can print J5 = 324 deg for the pose the controller
        # will reach as -36 deg. Same arm, alarming number. J6 is NOT
        # wrapped - there the accumulated angle is the camera cable.
        wrapped = (allq + 180.0) % 360.0 - 180.0
        print("  joint    min      max     (J1-J5 wrapped to +/-180)")
        for j in range(5):
            print(f"    J{j+1}  {wrapped[:, j].min():8.1f} "
                  f"{wrapped[:, j].max():8.1f}")
        print(f"    J6  {allq[:, 5].min():8.1f} {allq[:, 5].max():8.1f}"
              f"   <- cable, not wrapped")
        j6 = max(abs(allq[:, 5].min()), abs(allq[:, 5].max()))
        print(f"  wrist-3 worst            : {j6:.0f} deg "
              f"(limit {cfg.MAX_J6_DEG:.0f})")
        if j6 > cfg.MAX_J6_DEG:
            print("\n*** REFUSING: the camera cable would wind up. "
                  "Regenerate the grid.")
            return False
    if bad:
        print("\n  unsolvable touches will be SKIPPED.")
    # Second line of defence: the generator already moved colliding poses
    # onto clear arm configurations, but a stale or hand-edited pose file
    # would not have been through that. Re-measure what will actually run.
    worst = None
    for s in steps:
        if not s["ok"]:
            continue
        for tag, q in (("hover", s["q_hover"]), ("press", s["q_press"]),
                       ("above", s["q_top"])):
            g, where = collision.clearance(q, _ur5_dh)
            if worst is None or g < worst[0]:
                worst = (g, s["i"] + 1, tag, where)
    if worst is not None:
        g, idx, tag, where = worst
        print(f"  tool vs arm, worst     : {g*1000:.1f} mm "
              f"(touch {idx} at the {tag} pose, {where})")
        if g * 1000.0 < cfg.MIN_LINK_CLEARANCE_MM:
            print(f"\n*** REFUSING: the tool comes within "
                  f"{g*1000:.1f} mm of the arm, under the "
                  f"{cfg.MIN_LINK_CLEARANCE_MM:.0f} mm minimum.")
            print("    Regenerate the grid - make_nusense_poses.py moves "
                  "colliding poses onto\n    a clear arm configuration.")
            return False

    depth = poses["press_depth_mm"].max()
    if depth > cfg.MAX_PRESS_DEPTH_MM:
        print(f"\n*** REFUSING: pose file presses {depth} mm, over the "
              f"{cfg.MAX_PRESS_DEPTH_MM} mm gel ceiling.")
        return False
    print(f"\n  -> grid is runnable. Press depth {depth:.1f} mm "
          "(POSITION controlled - nothing will stop it but you).")
    return True


# --------------------------------------------------------------------------- #
#                                   ONE TOUCH                                 #
# --------------------------------------------------------------------------- #

def touch_one(trace, cam, host, step, expected_from, out_dir):
    """transit -> settle -> reference still -> press -> hold -> still -> retract."""
    reader = trace.reader
    row = step["row"]
    tag = f"s{int(row['strip'])}p{int(row['point'])}"

    # --- transit ---------------------------------------------------------
    trace.phase = "transit"
    here, _ = reader.latest()
    if here is None:
        raise TransitFailed("no robot pose to lift from")
    here = np.array(here, float)
    off = float(np.linalg.norm(here[:3] - expected_from[:3]))
    if off > 0.010:
        raise TransitFailed(
            f"arm is {off*1000:.0f} mm from where touch {step['i']+1} was "
            "checked to start - refusing to move")
    send_transit(host, here, step["lift"], step["hover"], step["standoff"],
                 step["q_top"], trace.log)
    if not wait_arrived(reader, step["hover"], trace.log):
        raise TransitFailed(f"never settled on the hover of touch {step['i']+1}")

    clip = cam.start_clip(tag)

    # --- settle, then the reference image of the undeformed grid ---------
    trace.phase = "settle"
    sleep_polling(cfg.SETTLE_S, trace.log)
    ref = cam.mark(f"{tag}_ref", meta="hover")

    # --- press to a fixed depth past the calibrated surface --------------
    trace.phase = "press"
    send_movel(host, step["press"], poll=trace.log)
    wait_until_settled(reader, timeout=10.0, poll=trace.log)
    pose_d, _ = reader.latest()
    reached = float(np.linalg.norm(
        np.array(pose_d[:3]) - step["hover"][:3])) * 1000.0

    # --- hold, and the measurement image ---------------------------------
    trace.phase = "hold"
    sleep_polling(cfg.DWELL_S, trace.log)
    img = cam.mark(f"{tag}_press", meta=f"depth_cmd={row['press_depth_mm']}")

    # --- retract ---------------------------------------------------------
    trace.phase = "retract"
    send_movel(host, step["hover"], poll=trace.log)
    wait_until_settled(reader, timeout=10.0, poll=trace.log)
    cam.stop_clip()

    rel = (lambda p: os.path.relpath(p, out_dir) if p else "")
    return {
        "reason": "ok",
        "reached_depth_mm": reached,
        "ref_image": rel(ref), "press_image": rel(img), "clip": rel(clip),
    }


def summary_row(step, res):
    row = step["row"]
    h, p = step["hover"], step["press"]
    return [step["i"] + 1, int(row["strip"]), int(row["point"]),
            row["strip_angle_deg"], row["height_frac"],
            row["local_radius_mm"], row["press_depth_mm"],
            res.get("reason", ""),
            f"{res['reached_depth_mm']:.2f}" if "reached_depth_mm" in res else "",
            f"{row['x']:.5f}", f"{row['y']:.5f}", f"{row['z']:.5f}",
            f"{p[0]:.5f}", f"{p[1]:.5f}", f"{p[2]:.5f}",
            f"{h[3]:.5f}", f"{h[4]:.5f}", f"{h[5]:.5f}",
            res.get("ref_image", ""), res.get("press_image", ""),
            res.get("clip", "")]


# --------------------------------------------------------------------------- #
#                                     MAIN                                    #
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", default=cfg.POSES_CSV)
    ap.add_argument("--limit", type=int, help="first N touches only")
    ap.add_argument("--camera", default=cfg.CAMERA,
                    help="'auto', a number, /dev/videoN, or part of a "
                         "/dev/v4l/by-id name (default %(default)s)")
    ap.add_argument("--no-camera", action="store_true",
                    help="motion only - do not even try to open the camera")
    ap.add_argument("--check", action="store_true",
                    help="offline reachability and limit check. No robot.")
    ap.add_argument("--no-return", action="store_true",
                    help="leave the arm on the last hover instead of going "
                         "back to the start pose")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    poses = pd.read_csv(args.poses)
    if args.limit:
        poses = poses.head(args.limit)
    steps = plan(poses)
    ok = check(steps, poses)
    if args.check:
        return
    if not ok:
        return

    print(f"\nposes  : {len(poses)} from {args.poses}")
    print(f"tool   : {cfg.TOOL_TIP_OFFSET[2]*1000:.1f} mm flange to pad, "
          f"{cfg.PAD_SHORT_MM:.0f} x {cfg.PAD_LONG_MM:.0f} mm face")
    print(f"timing : settle {cfg.SETTLE_S:.0f} s + dwell {cfg.DWELL_S:.0f} s "
          f"per touch")
    if args.dry_run:
        print("\n--dry-run: nothing sent to the robot, no camera opened.")
        return

    host = select_host()
    specimen = input("Specimen name for this recording: ").strip().replace(" ", "_")
    if not specimen:
        specimen = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(cfg.DATA_DIR, specimen)
    if os.path.exists(out_dir):
        n = 2
        while os.path.exists(f"{out_dir}_{n}"):
            n += 1
        out_dir = f"{out_dir}_{n}"
        print(f"  that name exists - recording into {os.path.basename(out_dir)}")
    os.makedirs(out_dir, exist_ok=True)

    cam = NuSenseCamera(out_dir, index=args.camera, fps=cfg.CLIP_FPS,
                        still_ext=cfg.STILL_EXT)
    if args.no_camera:
        print("  [camera] skipped (--no-camera): motion only, no images")
    elif not cam.open():
        print("\n*** No camera. The run can proceed as a MOTION TEST, but it")
        print("    will record no images at all - summary rows will have")
        print("    empty image paths.")
        if input("    Continue without images? (yes/no): ").strip().lower() != "yes":
            return

    reader = RobotPoseReader(host)
    reader.connect()
    reader.start()
    t0 = time.time()
    while reader.latest()[0] is None:
        if reader.error is not None:
            raise reader.error
        if time.time() - t0 > 5.0:
            raise TimeoutError("no pose from the robot realtime stream")
        time.sleep(0.05)
    print("Robot pose stream OK.")

    # The pad must start clear of the phantom: the transit lifts from
    # wherever the arm is, and that lift was never checked from inside it.
    apex_z = pd.read_csv(paths.SURFACE_POINTS_BASE)["z"].max()
    here, _ = reader.latest()
    pad_z = (np.array(here[:3])
             + rotvec_to_matrix(here[3:]) @ cfg.TOOL_TIP_OFFSET)[2]
    clear_mm = (pad_z - apex_z) * 1000.0
    print(f"pad sits {clear_mm:.0f} mm above the phantom apex")
    if clear_mm < START_CLEARANCE_MM:
        print(f"\n*** REFUSING TO RUN: the pad must start at least "
              f"{START_CLEARANCE_MM:.0f} mm above the apex.")
        print("    Jog the arm clear, or run execution/go_pre_pose.py first.")
        reader.stop_reading()
        cam.close()
        return

    input(f"\nAbout to press {len(poses)} point(s) to "
          f"{poses['press_depth_mm'].max():.1f} mm past the surface.\n"
          "This press is POSITION controlled - no sensor will stop it.\n"
          "Supervise, hand on the e-stop. Enter to start ...")

    rows, summary = [], []
    trace = Trace(reader, rows)

    def save():
        with open(os.path.join(out_dir, "trajectory.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(TRAJ_HEAD); w.writerows(rows)
        with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(SUMMARY_HEAD); w.writerows(summary)
        cam.save_index(os.path.join(out_dir, "frames.csv"))
        print(f"saved {len(rows)} pose rows and {len(summary)} touches "
              f"-> {out_dir}")

    expected_from = np.array(here, float)
    stopped_hard = False
    try:
        for step in steps:
            trace.touch = step["i"] + 1
            trace.strip = int(step["row"]["strip"])
            trace.point = int(step["row"]["point"])
            if not step["ok"]:
                print(f"  touch {step['i']+1}: {step['why']} - skipped")
                summary.append(summary_row(step, {"reason": "unsolvable"}))
                continue
            try:
                res = touch_one(trace, cam, host, step, expected_from, out_dir)
            except TransitFailed as e:
                print(f"\n*** TRANSIT STOPPED: {e}")
                emergency_stop(host)
                summary.append(summary_row(step, {"reason": "transit_failed"}))
                stopped_hard = True
                break
            summary.append(summary_row(step, res))
            expected_from = step["hover"]
            print(f"  touch {step['i']+1}/{len(steps)}  strip "
                  f"{trace.strip} point {trace.point}: moved "
                  f"{res['reached_depth_mm']:.1f} mm from hover"
                  + ("" if res["press_image"] else "   [no image]"))
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        # Park the arm clear of the phantom before shutting the readers down.
        # NOT after an emergency stop: the arm is where it is for a reason
        # then, and commanding a fresh move would override the stop.
        if stopped_hard:
            print("\nleft where it stopped - clear the fault before moving it")
        elif args.no_return:
            print("\n--no-return: left on the last hover")
        else:
            print("\nreturning to the start pose ...")
            if not return_to_start(host, reader, trace.log):
                print("  did not confirm arrival - check where the arm is")
        reader.stop_reading()
        cam.close()
        save()


if __name__ == "__main__":
    main()
