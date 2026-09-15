#!/usr/bin/env python3
"""Fixed-depth XELA palpation: press a set distance past first contact.

HOW THIS DIFFERS FROM xela_palpation.py
xela_palpation.py presses until the pad's TOTAL response reaches a count
target, so the LOAD is held constant and the DEPTH varies with how soft the
specimen is - 5.2 to 9.8 mm across the six specimens measured there. This
script inverts that: the DEPTH is fixed and the load is whatever the
specimen gives back at that depth. Every pose gets the same geometric
stimulus, and the raw taxel response at the bottom of the press is the
measurement.

Neither replaces the other. A constant-load sweep and a constant-depth
sweep answer different questions, so this is a second script rather than a
flag on the first one, and xela_palpation.py is untouched.

WHAT IS REUSED, UNCHANGED
Everything up to the moment of first contact is imported from
xela_palpation.py rather than reimplemented: the two reader threads, the
contact thresholds (CONTACT_PEAK_COUNTS / CONTACT_TOTAL_COUNTS), the
transit lifts, the offline IK solve that refuses to run a grid exceeding
the joint limits, the per-taxel count ceiling and the absolute travel cap.
Only the press stop criterion and the recording at the bottom are new.
Changing a contact threshold in xela_palpation.py changes it here too.

PER POSE
  transit   lift clear of the phantom, then movej to the approach pose
  settle    SETTLE_S, then a free-air baseline for this pose
  approach  one movel along tool +Z, stopped by the sensor on first contact
  press     one movel to EXACTLY contact + depth along tool +Z
  hold      DWELL_S at that depth; the mean of the samples taken here is
            what lands in the summary row
  retract   back to the contact point, then back out to the approach pose

OUTPUT (Xela_sensor/palpation/data/fixed_depth/)
  <name>.csv          every polled sample, all phases, carrying depth_mm
  <name>_summary.csv  one row per press: which pose, the depth commanded,
                      the depth actually reached, and the 48 raw counts at
                      that depth next to the 48-value baseline they are
                      relative to - so any derived quantity is recoverable
                      without going back to the robot

Usage:
    python3 xela_fixed_depth.py --check            # offline, no robot
    python3 xela_fixed_depth.py --motion-only      # URSim transit check
    python3 xela_fixed_depth.py --depth 2
    python3 xela_fixed_depth.py --depths 1,2,3     # several depths, one approach
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, _THIS_DIR)

import paths
from pose_utils import rotvec_to_matrix, ur5_ik_near, UR5_IK_SEED
from xela_palpation import (
    XelaReader, SimXelaReader, RobotPoseReader, XelaStalled,
    send_movej, send_movel, move_until, wait_until_settled, sleep_polling,
    emergency_stop, select_host, check_poses,
    N_TAXELS, CONTACT_PEAK_COUNTS, CONTACT_TOTAL_COUNTS,
    MAX_PEAK_COUNTS, MAX_OVER_RANGE_POSES,
    APPROACH_SPEED_MS, PRESS_SPEED_MS,
    APPROACH_STEP_M, MAX_APPROACH_STEPS, STEP_M, MAX_PRESS_STEPS,
    SETTLE_S, DWELL_S, LOG_HZ, TRANSIT_LIFT_M, RING_CHANGE_LIFT_M,
    DATA_DIR,
)

# =========================================================================
# ==                      PRESS DEPTH - CHANGE HERE                      ==
# =========================================================================
# How far to press PAST first contact, in millimetres. This is the entire
# stop criterion for the press: it ends at this depth regardless of what
# the taxels read. The count ceiling further down is a safety abort, not a
# target.
#
# Give more than one value to record at several depths within a SINGLE
# approach: the pad stops, holds and records at each in turn, shallowest
# first, then retracts once. Each depth gets its own summary row.
#   -> on the command line:  --depth 2      or      --depths 1,2,3
#
# Note when using several values: the pad is viscoelastic, so a reading at
# 3 mm taken after holding at 1 and 2 mm is not identical to one taken by
# pressing straight to 3 mm. For strict comparisons, use one depth per run.
PRESS_DEPTHS_MM = [2.0]
# =========================================================================
#
# WHAT "DEPTH" IS MEASURED FROM
# Zero is where the SENSOR FIRED, not where the phantom surface nominally
# is. Detection needs CONTACT_PEAK_COUNTS on a taxel and
# CONTACT_TOTAL_COUNTS across the pad, and building that up already takes
# some penetration - so the pad is slightly into the silicone before depth
# zero is set, and how much depends on how soft the specimen is. A soft
# specimen has to be pushed further to raise the same counts, so it carries
# more of this hidden pre-penetration than a firm one.
#
# That is inherent to any contact-triggered depth reference and it is the
# same convention xela_palpation.py uses. It does not affect repeatability
# on one specimen, but it does mean "2 mm" is not the same absolute
# indentation across specimens of different stiffness. The summary records
# contact_peak, contact_total and approach_travel_mm per press so the
# effect can be quantified rather than assumed away.
#
# ACCURACY: the press is a movel to an exact Cartesian target, so it lands
# on it; the predicate below ends the wait once within DEPTH_TOL_MM, which
# can leave it up to that much short. That is below the UR5's own
# repeatability, and the depth actually reached is measured from the robot
# and written to depth_actual_mm for every press - use that column, not the
# commanded one, when the exact number matters.

# =========================================================================
# ==                    REPEATS PER POSE - CHANGE HERE                   ==
# =========================================================================
# Full touch cycles per pose: settle -> approach -> press -> retract, all
# of it, repeated. Each cycle re-detects contact and takes its own fresh
# baseline, so the repeats are independent measurements rather than one
# press sampled twice, and each writes its own summary row tagged with its
# `rep` index.
#
# 1 for now. Raise it here, or pass --repeats N, when repeatability or
# averaging at the same spot is wanted. Nothing else needs to change.
REPEATS = 1
# =========================================================================

# Close enough to the commanded depth to call it arrived. The press is a
# position-controlled movel to an exact target, so this only ends the wait
# a few hundredths of a millimetre early; the depth actually reached is
# measured from the robot and recorded either way.
DEPTH_TOL_MM = 0.05

# Absolute backstop, unchanged from xela_palpation.py (~18 mm). A 1-3 mm
# press cannot reach it - it is here so that a press which somehow fails to
# register depth still cannot drive in indefinitely.
HARD_TRAVEL_CAP_MM = MAX_PRESS_STEPS * STEP_M * 1000.0

# Fixed-depth runs live in their own folder: rederive.py globs the
# count-target recordings by name, and replaying a fixed-depth trace at a
# different count target would be meaningless.
OUT_DIR = os.path.join(DATA_DIR, "fixed_depth")

RAW_HEAD = [f"raw_{ax}{i}" for i in range(N_TAXELS) for ax in ("x", "y", "z")]
BASE_HEAD = [f"base_{ax}{i}" for i in range(N_TAXELS) for ax in ("x", "y", "z")]

TRAJ_HEAD = ["t", "pose", "rep", "phase", "depth_mm", "target_mm",
             "peak_counts", "total_counts", "speed",
             "px", "py", "pz", "rx", "ry", "rz"] + RAW_HEAD

SUMMARY_HEAD = ["pose", "rep", "strip", "depth_target_mm", "depth_actual_mm",
                "reason", "peak_counts", "total_counts", "n_live_taxels",
                "contact_peak", "contact_total", "approach_travel_mm",
                "contact_x", "contact_y", "contact_z",
                "press_x", "press_y", "press_z",
                "rx", "ry", "rz"] + RAW_HEAD + BASE_HEAD


class Recorder:
    """Baseline-relative reads plus the trajectory log.

    Mirrors Session.read/Session.log in xela_palpation.py. Kept separate
    rather than subclassed because the trajectory here carries depth_mm and
    target_mm columns, which the count-target format has no place for.
    """

    def __init__(self, xela, reader, rows):
        self.xela, self.reader, self.rows = xela, reader, rows
        self.baseline = None
        self.pose_i = 0
        self.rep = 0
        self.phase = "init"
        self.origin = None      # TCP xyz at first contact - depth zero
        self.target_mm = 0.0

    def read(self):
        """(counts48, delta48, peak, total) or Nones before a baseline."""
        vals = self.xela.sample()
        if vals is None:
            return None, None, None, None
        if self.baseline is None:
            return vals, None, None, None
        d = vals - self.baseline
        dz = d[2::3]
        return vals, d, float(dz.max()), float(np.abs(dz).sum())

    def depth_mm(self):
        """How far past first contact the TCP currently is."""
        if self.origin is None:
            return 0.0
        pose, _ = self.reader.latest()
        if pose is None:
            return 0.0
        return float(np.linalg.norm(np.array(pose[:3]) - self.origin)) * 1000.0

    def log(self):
        vals, _, peak, total = self.read()
        if vals is None:
            return None, None
        pose, speed = self.reader.latest()
        if pose is None:
            return peak, total
        self.rows.append(
            [f"{time.time():.6f}", self.pose_i, self.rep, self.phase,
             f"{self.depth_mm():.3f}", f"{self.target_mm:.2f}",
             "" if peak is None else f"{peak:.0f}",
             "" if total is None else f"{total:.0f}",
             f"{speed:.6f}"]
            + [f"{v:.6f}" for v in pose]
            + [f"{v:.0f}" for v in vals])
        return peak, total

    def take_baseline(self, seconds=0.5):
        buf, end = [], time.time() + seconds
        while time.time() < end:
            v = self.xela.sample()
            if v is not None:
                buf.append(v)
            time.sleep(0.005)
        if len(buf) < 5:
            return False
        self.baseline = np.mean(buf, axis=0)
        return True

    def mean_sample(self, seconds):
        """Mean raw counts over `seconds`, logging the whole time.

        Averaged rather than grabbed instantaneously: the pad is held still
        at depth here, so the spread over the window is noise. The
        instantaneous trace is still in the trajectory file, tagged 'hold'.
        """
        buf, end = [], time.time() + seconds
        while time.time() < end:
            v = self.xela.sample()
            if v is not None:
                buf.append(v)
            self.log()
            time.sleep(1.0 / LOG_HZ)
        if not buf:
            return None
        return np.mean(buf, axis=0)


def press_one(rec, host, approach_pose, q_approach, depths_mm, ring_change):
    """One full touch cycle at one pose. Returns a list of result dicts,
    one per depth reached (empty-ish single entry if it never touched)."""
    reader = rec.reader

    # --- transit ---------------------------------------------------------
    # Lift straight up first. The approach poses sit only ~10 mm off the
    # surface and a joint-space path between two of them bulges, so without
    # this the pad can brush the phantom on the way. Same reasoning and the
    # same two lift heights as xela_palpation.press_one.
    rec.phase = "transit"
    rec.origin = None
    rec.target_mm = 0.0
    here, _ = reader.latest()
    if here is not None:
        lift = RING_CHANGE_LIFT_M if ring_change else TRANSIT_LIFT_M
        up = np.array(here[:3]).copy()
        up[2] += lift
        send_movel(host, np.concatenate([up, here[3:]]), poll=rec.log)
        wait_until_settled(reader, timeout=8.0, poll=rec.log)
    if q_approach is not None:
        send_movej(host, q_approach, poll=rec.log)
    else:
        send_movel(host, approach_pose, poll=rec.log)
    wait_until_settled(reader, timeout=8.0, poll=rec.log)

    # --- settle + free-air baseline --------------------------------------
    # The pad sits well below its pre-press level for a while after a
    # press, so a baseline taken too soon carries the previous pose in it.
    rec.phase = "settle"
    rec.baseline = None
    sleep_polling(SETTLE_S, rec.log)
    if not rec.take_baseline():
        return [{"reason": "no_xela_data"}]

    approach_pose = np.asarray(approach_pose, dtype=float)
    z_axis = rotvec_to_matrix(approach_pose[3:])[:, 2]

    # --- approach: contact detection is UNCHANGED ------------------------
    rec.phase = "approach"
    far = np.concatenate([approach_pose[:3]
                          + MAX_APPROACH_STEPS * APPROACH_STEP_M * z_axis,
                          approach_pose[3:]])

    def contact_pred():
        peak, total = rec.read()[2:]
        if peak is None:
            return None
        return (peak, total) if (peak >= CONTACT_PEAK_COUNTS
                                 and total >= CONTACT_TOTAL_COUNTS) else None

    trig, _ = move_until(host, reader, far, APPROACH_SPEED_MS, contact_pred,
                         rec.log,
                         timeout_s=MAX_APPROACH_STEPS * APPROACH_STEP_M
                         / APPROACH_SPEED_MS + 8.0)
    if trig is None:
        rec.phase = "retract"
        send_movel(host, approach_pose, poll=rec.log)
        wait_until_settled(reader, timeout=8.0, poll=rec.log)
        return [{"reason": "no_contact"}]

    contact_peak, contact_total = trig
    pose_c, _ = reader.latest()
    contact_xyz = np.array(pose_c[:3])
    rec.origin = contact_xyz        # every depth below is measured from here
    approach_travel = float(np.linalg.norm(
        contact_xyz - approach_pose[:3])) * 1000.0

    results = []
    try:
        for d_mm in depths_mm:
            # --- press to exactly this depth ---------------------------
            # A movel to an explicit Cartesian target, NOT a move stopped
            # by the sensor: position control is what makes the depth
            # repeatable. The predicate only ends the wait on arrival and
            # keeps the safety guards live during the move.
            rec.phase = "press"
            rec.target_mm = d_mm
            target = np.concatenate([contact_xyz + (d_mm / 1000.0) * z_axis,
                                     approach_pose[3:]])
            state = {"reason": None}

            def depth_pred(_d=d_mm):
                _, _, peak, _total = rec.read()
                if peak is None:
                    return None
                # Safety stays on PEAK: the module limit is about
                # overloading an individual taxel, which a shallow press
                # can still do on a corner contact.
                if peak >= MAX_PEAK_COUNTS:
                    state["reason"] = "over_range"
                    return "over_range"
                now = rec.depth_mm()
                if now >= HARD_TRAVEL_CAP_MM:
                    state["reason"] = "travel_cap"
                    return "travel_cap"
                if now >= _d - DEPTH_TOL_MM:
                    return "depth"
                return None

            move_until(host, reader, target, PRESS_SPEED_MS, depth_pred,
                       rec.log,
                       timeout_s=d_mm / (PRESS_SPEED_MS * 1000.0) + 10.0)
            wait_until_settled(reader, timeout=5.0, poll=rec.log)

            # --- hold at depth and record --------------------------------
            rec.phase = "hold"
            vals = rec.mean_sample(DWELL_S)
            pose_d, _ = reader.latest()
            actual_mm = float(np.linalg.norm(
                np.array(pose_d[:3]) - contact_xyz)) * 1000.0
            if vals is None:
                results.append({"reason": "no_xela_data",
                                "target_mm": d_mm, "actual_mm": actual_mm})
                break
            dz = (vals - rec.baseline)[2::3]
            results.append({
                "reason": state["reason"] or "ok",
                "target_mm": d_mm,
                "actual_mm": actual_mm,
                "peak": float(dz.max()),
                "total": float(np.abs(dz).sum()),
                "n_live": int((dz >= CONTACT_PEAK_COUNTS).sum()),
                "contact_peak": contact_peak,
                "contact_total": contact_total,
                "approach_mm": approach_travel,
                "contact_xyz": contact_xyz,
                "press_xyz": np.array(pose_d[:3]),
                "rot": approach_pose[3:],
                "raw": vals,
                "base": rec.baseline,
            })
            if state["reason"] == "over_range":
                # A taxel is already at the ceiling; pressing to the next
                # depth would only push it further in.
                break
    finally:
        # --- retract -----------------------------------------------------
        # Back to the contact point first, then out to the approach pose.
        # In a finally block so an exception mid-press still lifts the pad
        # off the phantom instead of leaving it loaded.
        rec.phase = "retract"
        rec.target_mm = 0.0
        send_movel(host, np.concatenate([contact_xyz, approach_pose[3:]]),
                   poll=rec.log)
        wait_until_settled(reader, timeout=8.0, poll=rec.log)
        send_movel(host, approach_pose, poll=rec.log)
        wait_until_settled(reader, timeout=8.0, poll=rec.log)
        rec.origin = None

    return results


def choose_out_names(base_dir):
    """Name this recording, never overwriting an existing one.

    Same rule as select_out_names in xela_palpation.py: a repeat of the
    same specimen becomes _2, _3 rather than destroying the first run.
    """
    os.makedirs(base_dir, exist_ok=True)
    name = input("Specimen name for this recording "
                 "(blank for a timestamp): ").strip().replace(" ", "_")
    if not name:
        name = time.strftime("%Y%m%d_%H%M%S") + "_fixdepth"
    if os.path.exists(os.path.join(base_dir, f"{name}.csv")):
        n = 2
        while os.path.exists(os.path.join(base_dir, f"{name}_{n}.csv")):
            n += 1
        name = f"{name}_{n}"
        print(f"  that name exists - recording as '{name}' instead")
    return (os.path.join(base_dir, f"{name}.csv"),
            os.path.join(base_dir, f"{name}_summary.csv"))


def parse_depths(args):
    if args.depths:
        out = [float(x) for x in args.depths.split(",") if x.strip()]
    elif args.depth is not None:
        out = [float(args.depth)]
    else:
        out = list(PRESS_DEPTHS_MM)
    if not out:
        raise SystemExit("no press depth given")
    if any(d <= 0 for d in out):
        raise SystemExit("press depths must be positive")
    if max(out) >= HARD_TRAVEL_CAP_MM:
        raise SystemExit(f"press depth must stay below the travel cap "
                         f"({HARD_TRAVEL_CAP_MM:.0f} mm)")
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses",
                    default=os.path.join(paths.DATA, "xela_poses_nano17reg.csv"),
                    help="pad-sized pose grid from make_xela_poses.py")
    ap.add_argument("--limit", type=int, help="first N poses only")
    ap.add_argument("--depth", type=float,
                    help=f"press this far past contact, in mm "
                         f"(default {PRESS_DEPTHS_MM[0]})")
    ap.add_argument("--depths",
                    help="comma-separated depths to record within one "
                         "approach, e.g. 1,2,3")
    ap.add_argument("--repeats", type=int, default=REPEATS,
                    help="full touch cycles per pose (default %(default)s)")
    ap.add_argument("--check", action="store_true",
                    help="offline reachability/joint-limit check. No robot, "
                         "no sensor. Run this before any sweep.")
    ap.add_argument("--motion-only", action="store_true",
                    help="visit each approach pose and stop - no descent, no "
                         "press. For URSim, where there is nothing to touch.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    depths = parse_depths(args)
    poses = pd.read_csv(args.poses)
    if args.limit:
        poses = poses.head(args.limit)

    if args.check:
        check_poses(poses, HARD_TRAVEL_CAP_MM)
        return

    print(f"poses   : {len(poses)} from {args.poses}")
    print(f"depths  : {', '.join(f'{d:g}' for d in depths)} mm past first "
          f"contact   ({args.repeats} cycle(s) per pose)")
    print(f"guards  : abort a press at {MAX_PEAK_COUNTS:.0f} peak counts, "
          f"{HARD_TRAVEL_CAP_MM:.0f} mm travel cap")
    print(f"speeds  : approach {APPROACH_SPEED_MS*1000:.0f} mm/s, press "
          f"{PRESS_SPEED_MS*1000:.0f} mm/s")
    per_pose = (2.0 + SETTLE_S
                + MAX_APPROACH_STEPS * APPROACH_STEP_M / APPROACH_SPEED_MS * 0.5
                + sum(depths) / (PRESS_SPEED_MS * 1000.0)
                + len(depths) * DWELL_S + 3.0)
    print(f"estimate: ~{len(poses) * args.repeats * per_pose / 60:.0f} min")
    if args.dry_run:
        print("\n--dry-run: nothing sent to the robot.")
        return

    host = select_host()
    xela = XelaReader()
    try:
        xela.start()
        xela.wait_for_data()
        print("XELA OK.")
    except (RuntimeError, TimeoutError) as e:
        # URSim has no phantom to touch, so a motion check does not need the
        # sensor. Outside that case, refuse: the tactile signal is the only
        # contact guard there is.
        if not args.motion_only:
            raise
        print(f"XELA unavailable ({e.__class__.__name__}) - using a synthetic "
              "reader for the motion check.")
        xela = SimXelaReader()
        xela.start()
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

    # Solve the whole sequence offline and REFUSE to move if anything is out
    # of limits - the controller must not be left to pick IK branches.
    print("\nsolving joint targets for the whole sequence ...")
    seed = UR5_IK_SEED
    q_list, unsolved, over = [], [], []
    for i, (_, row) in enumerate(poses.iterrows()):
        ap_pose = np.array([row["approach_x"], row["approach_y"],
                            row["approach_z"], row["approach_rx"],
                            row["approach_ry"], row["approach_rz"]])
        q, ok = ur5_ik_near(ap_pose, seed)
        if not ok:
            unsolved.append(i)
            q_list.append(None)
            continue
        seed = q
        q_list.append(q)
        if np.max(np.abs(np.degrees(q))) > 360.0:
            over.append(i)
    if unsolved:
        print(f"  {len(unsolved)} pose(s) have no IK solution: {unsolved[:10]}"
              "  (these will be SKIPPED)")
    if over:
        print(f"\n*** REFUSING TO RUN: {len(over)} pose(s) exceed +/-360 deg "
              f"joint limits: {over[:10]}")
        print("    Regenerate with make_xela_poses.py (wrist minimisation is "
              "on by default).")
        reader.stop_reading()
        xela.stop()
        return

    if args.motion_only:
        input(f"\nMOTION ONLY: visiting {len(poses)} approach pose(s). No "
              "descent, no press. Enter to start ...")
    else:
        input(f"\nAbout to press {len(poses)} pose(s) to "
              f"{', '.join(f'{d:g}' for d in depths)} mm past contact. "
              "Supervise, hand on the e-stop. Enter to start ...")

    traj_path, summ_path = choose_out_names(OUT_DIR)
    rows, summary = [], []
    rec = Recorder(xela, reader, rows)

    def save():
        with open(traj_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(TRAJ_HEAD)
            w.writerows(rows)
        with open(summ_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(SUMMARY_HEAD)
            w.writerows(summary)
        print(f"\nsaved {len(rows)} rows -> {traj_path}")
        print(f"saved {len(summary)} press rows -> {summ_path}")

    def summary_row(i, rep, strip, r):
        """One CSV row from one result dict, padded when it never touched."""
        if "raw" not in r:
            return ([i, rep, strip, r.get("target_mm", ""),
                     f"{r['actual_mm']:.3f}" if "actual_mm" in r else "",
                     r["reason"]] + [""] * 15
                    + [""] * len(RAW_HEAD) + [""] * len(BASE_HEAD))
        c, p, rot = r["contact_xyz"], r["press_xyz"], r["rot"]
        return ([i, rep, strip, f"{r['target_mm']:.2f}",
                 f"{r['actual_mm']:.3f}", r["reason"],
                 f"{r['peak']:.0f}", f"{r['total']:.0f}", r["n_live"],
                 f"{r['contact_peak']:.0f}", f"{r['contact_total']:.0f}",
                 f"{r['approach_mm']:.2f}",
                 f"{c[0]:.5f}", f"{c[1]:.5f}", f"{c[2]:.5f}",
                 f"{p[0]:.5f}", f"{p[1]:.5f}", f"{p[2]:.5f}",
                 f"{rot[0]:.5f}", f"{rot[1]:.5f}", f"{rot[2]:.5f}"]
                + [f"{v:.0f}" for v in r["raw"]]
                + [f"{v:.0f}" for v in r["base"]])

    prev_ring = None
    n_over = 0
    try:
        for i, (_, row) in enumerate(poses.iterrows()):
            strip = int(row.get("strip", -1))
            approach = [row["approach_x"], row["approach_y"], row["approach_z"],
                        row["approach_rx"], row["approach_ry"],
                        row["approach_rz"]]
            q_i = q_list[i]
            if q_i is None:
                print(f"  pose {i+1}/{len(poses)}: no IK solution - skipped")
                summary.append(summary_row(i, 0, strip, {"reason": "unsolvable"}))
                continue

            # --- repeat cycles at this pose ------------------------------
            # One full touch per iteration, each with its own baseline and
            # its own contact detection. See the REPEATS block at the top.
            for rep in range(args.repeats):
                rec.pose_i, rec.rep = i, rep
                try:
                    if args.motion_only:
                        rec.phase = "transit"
                        send_movej(host, q_i, poll=rec.log)
                        wait_until_settled(reader, timeout=8.0, poll=rec.log)
                        results = [{"reason": "motion_only"}]
                    else:
                        results = press_one(
                            rec, host, approach, q_i, depths,
                            ring_change=(prev_ring is not None
                                         and strip != prev_ring and rep == 0))
                except XelaStalled as e:
                    print(f"\n*** XELA STREAM STALLED: {e}")
                    print("    Stopping - without a tactile signal this would "
                          "drive blind.")
                    emergency_stop(host)
                    summary.append(summary_row(i, rep, strip,
                                               {"reason": "xela_stalled"}))
                    raise KeyboardInterrupt

                for r in results:
                    summary.append(summary_row(i, rep, strip, r))
                    if "raw" in r:
                        print(f"  pose {i+1}/{len(poses)} rep {rep+1}: "
                              f"{r['actual_mm']:5.2f} mm  peak {r['peak']:5.0f} "
                              f"total {r['total']:6.0f}  "
                              f"{r['n_live']:2d} taxel(s)"
                              + ("" if r["reason"] == "ok"
                                 else f"  [{r['reason']}]"))
                    else:
                        print(f"  pose {i+1}/{len(poses)} rep {rep+1}: "
                              f"[{r['reason']}]")

                if any(r["reason"] == "over_range" for r in results):
                    n_over += 1
                    if n_over >= MAX_OVER_RANGE_POSES:
                        print(f"\n*** {n_over} poses in a row hit the peak "
                              "ceiling - stopping. That is systematic: either "
                              "the depth is too\n    deep for this phantom, or "
                              "the pad is contacting far more sharply than "
                              "expected. ***")
                        emergency_stop(host)
                        raise KeyboardInterrupt
                else:
                    n_over = 0
            prev_ring = strip
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        reader.stop_reading()
        xela.stop()
        save()


if __name__ == "__main__":
    main()
