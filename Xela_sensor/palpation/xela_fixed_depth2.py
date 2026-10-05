#!/usr/bin/env python3
"""Fixed-depth XELA palpation, v2: transits that stay clear of the phantom.

WHAT CHANGED FROM xela_fixed_depth.py
The press is identical - same contact detection, same fixed-depth press,
same recording, same output format, same output folder. Only how the arm
travels from one pose to the next is different, because v1 grazed the egg.

The graze, reproduced offline with this file's --check model:
  v1 --motion-only sent a bare movej from one hover straight to the next. A
  movej is a straight line in JOINT space, which is a curve in space, and
  between two hovers only ~10 mm off the surface that curve dips into the
  phantom. On the pose-4 -> pose-5 transit (the first ring change) the pad
  passes 5.5 mm INSIDE the calibrated cone, and it goes inside again on
  seven later transits.
  A real (not --motion-only) v1 run lifted before its movej and did not
  penetrate, but the movej still dove straight down onto the hover, arriving
  up to 1.6 mm closer to the surface than the hover itself - the first
  margin a larger-than-CAD egg eats.

THE v2 TRANSIT - used by the real run AND by --motion-only
  1. movel straight up by the lift (base +Z)
  2. movej to the point that same lift ABOVE the next hover
  3. movel straight down onto the hover
All joint-space motion happens at altitude; the only motion near the
surface is a vertical line. On a cone standing apex-up, every point straight
above a hover is farther from the surface than the hover, so a transit
cannot come closer to the phantom than the hovers at its two ends. The three
moves go to the controller as ONE program, so the controller sequences them
itself rather than Python guessing when each move has finished. The descent
is a Cartesian movel, so the arm also lands exactly on the hover even though
the software IK behind the movej uses ideal DH parameters.

--check PROVES THIS RATHER THAN ASSUMING IT
It samples every transit the run will command through the UR5 forward
kinematics and measures the pad's clearance to the calibrated cone. A run
refuses to start if any transit enters the cone or dips below its hovers,
and refuses if the arm is not at the XELA start pose that the first transit
was checked from.

WHAT THIS DOES NOT FIX
Clearance is measured against cone.STL, and the eggs are not all that shape.
A larger egg sits closer to every hover than the CAD says. --check prints
each hover's clearance; if an egg is larger than that, the hover itself
touches it. That is a pose-grid problem - regenerate the grid with a larger
make_xela_poses.py --approach - not a transit problem.

Usage:
    python3 xela_fixed_depth2.py --check            # offline, no robot
    python3 xela_fixed_depth2.py --motion-only      # transits only
    python3 xela_fixed_depth2.py --depth 2
    python3 xela_fixed_depth2.py --depths 1,2,3     # several depths, one approach
"""

import argparse
import csv
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
import trimesh

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, _THIS_DIR)

import paths
from pose_utils import (rotvec_to_matrix, pose_str, ur5_fk, ur5_ik_near,
                        UR5_IK_SEED, TOOL_TIP_OFFSET,
                        A_approach_real, V_approach_real,
                        apex_start_tcp_pose, START_CLEARANCE_M,
                        XELA_START_POSE_ROTVEC, XELA_DEFAULT_TCP)
from xela_palpation import (
    XelaReader, SimXelaReader, RobotPoseReader, XelaStalled,
    send_movel, move_until, wait_until_settled, sleep_polling,
    emergency_stop, select_host, check_poses,
    N_TAXELS, CONTACT_PEAK_COUNTS, CONTACT_TOTAL_COUNTS,
    MAX_PEAK_COUNTS, MAX_OVER_RANGE_POSES,
    APPROACH_SPEED_MS, PRESS_SPEED_MS,
    APPROACH_STEP_M, MAX_APPROACH_STEPS, STEP_M, MAX_PRESS_STEPS,
    SETTLE_S, DWELL_S, LOG_HZ, SEND_SLEEP_S, SETTLE_SPEED_MS,
    ROBOT_CMD_PORT, DATA_DIR,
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
# zero is set, and how much depends on how soft the specimen is. The summary
# records contact_peak, contact_total and approach_travel_mm per press so
# the effect can be quantified rather than assumed away.
#
# ACCURACY: the press is a movel to an exact Cartesian target, so it lands
# on it; the predicate below ends the wait once within DEPTH_TOL_MM, which
# can leave it up to that much short. The depth actually reached is measured
# from the robot and written to depth_actual_mm - use that column.

# =========================================================================
# ==                    REPEATS PER POSE - CHANGE HERE                   ==
# =========================================================================
# Full touch cycles per pose. Each cycle lifts, comes back down, re-detects
# contact and takes its own fresh baseline, so repeats are independent
# measurements; each writes its own summary row tagged with its `rep`.
REPEATS = 1
# =========================================================================

# =========================================================================
# ==                     TRANSIT LIFT - CHANGE HERE                      ==
# =========================================================================
# How high the arm climbs (base +Z) before swinging to the next pose - and
# therefore the height it swings at. Ring changes swing furthest, so they
# climb higher; the first transit, out of the start pose, counts as one.
# --check re-measures clearance with whatever is set here, so changing
# these is safe to try: an unsafe value is refused before anything moves.
TRANSIT_LIFT_M = 0.05        # between poses on the same ring
RING_CHANGE_LIFT_M = 0.11    # onto a new ring (v1 used 0.09)

# How far back along the pose's OWN press axis the arm stops before moving
# in. The descent from altitude lands on that stand-off point, and the last
# leg runs straight down the press axis onto the hover - so the arm arrives
# square to the surface instead of dropping onto it vertically. Set it to 0
# to land on the hover directly from above.
NORMAL_STANDOFF_M = 0.025
# =========================================================================

# Joint speed for the swing at altitude - unchanged from v1's send_movej.
MOVEJ_A = 0.5
MOVEJ_V = 0.4

DEPTH_TOL_MM = 0.05

# Absolute backstop, unchanged from xela_palpation.py (~18 mm).
HARD_TRAVEL_CAP_MM = MAX_PRESS_STEPS * STEP_M * 1000.0

# --- transit clearance model ---------------------------------------------
# The pad is modelled as a disc that circumscribes the 24 x 28 mm face, so
# the reported clearance is slightly pessimistic at the rim. The mount
# behind the pad is not modelled.
PAD_RADIUS_M = np.hypot(12.0, 14.0) / 1000.0
PAD_RIM_POINTS = 16
PATH_SAMPLES_MOVEJ = 80
PATH_SAMPLES_MOVEL = 25
# A transit may not come closer to the cone than the nearer of its two end
# hovers by more than this. Geometrically the v2 transit never does; this
# catches a lift value or IK branch that breaks that.
DIP_TOL_MM = 1.0

# The first transit is checked from the XELA start pose. If the arm is
# further than this from it, that check says nothing about the real path.
START_TOL_M = 0.010
# Arrival at a hover: within this distance and still for ARRIVE_HOLD_S.
ARRIVE_TOL_M = 0.002
ARRIVE_HOLD_S = 0.3
TRANSIT_TIMEOUT_S = 45.0

# Contact this soon after leaving the hover means the pad was touching, or
# nearly touching, while its baseline was taken - the egg is larger than the
# pose grid allows for at that pose.
HOVER_CONTACT_WARN_MM = 1.0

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


class TransitFailed(RuntimeError):
    """The arm is not where a checked transit starts, or never arrived."""


# --------------------------------------------------------------------------- #
#                        CONE CLEARANCE MODEL (offline)                       #
# --------------------------------------------------------------------------- #

def load_cone_section(matrix_path):
    """The calibrated cone as a (rho, z) section about its vertical axis.

    calibrate_icp.py pins the axis vertical and fits translation only, so the
    calibrated phantom is cone.STL shifted - a surface of revolution about a
    vertical line. That makes clearance exact in 2D: distance from a point's
    (radius, height) to the section outline, negative inside.
    """
    T = np.loadtxt(matrix_path)
    mesh = trimesh.load(paths.CONE_STL)
    V = (mesh.vertices / 1000.0) @ T[:3, :3].T + T[:3, 3]
    cx = (V[:, 0].min() + V[:, 0].max()) / 2.0
    cy = (V[:, 1].min() + V[:, 1].max()) / 2.0
    rho = np.hypot(V[:, 0] - cx, V[:, 1] - cy)
    z = V[:, 2]
    zmin, zmax = z.min(), z.max()
    edges = np.linspace(zmin, zmax, 57)
    zs, rs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z <= hi)
        if m.any():
            zs.append((lo + hi) / 2.0)
            rs.append(rho[m].max())
    zs = np.array([zmin] + zs + [zmax])
    rs = np.array([rs[0]] + rs + [rs[-1]])
    outline = np.array([(0.0, zmin)] + list(zip(rs, zs)) + [(0.0, zmax)])
    return {"cx": cx, "cy": cy, "zmin": zmin, "zmax": zmax,
            "zs": zs, "rs": rs, "outline": outline}


def cone_clearance(P, cone):
    """Signed distance in metres from points P (N, 3) to the cone."""
    rho = np.hypot(P[:, 0] - cone["cx"], P[:, 1] - cone["cy"])
    z = P[:, 2]
    q = np.stack([rho, z], axis=1)
    A, B = cone["outline"][:-1], cone["outline"][1:]
    AB = B - A
    AQ = q[:, None, :] - A[None, :, :]
    t = np.clip((AQ * AB).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-12), 0, 1)
    nearest = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(q[:, None, :] - nearest, axis=-1).min(axis=1)
    inside = ((z >= cone["zmin"]) & (z <= cone["zmax"])
              & (rho <= np.interp(z, cone["zs"], cone["rs"])))
    return np.where(inside, -d, d)


_RIM_ANGLES = np.linspace(0, 2 * np.pi, PAD_RIM_POINTS, endpoint=False)


def pad_points(T):
    """Pad centre plus its rim, in base coordinates, for a 4x4 flange pose."""
    c = T[:3, 3] + T[:3, :3] @ TOOL_TIP_OFFSET
    rim = c + PAD_RADIUS_M * (np.cos(_RIM_ANGLES)[:, None] * T[:3, 0]
                              + np.sin(_RIM_ANGLES)[:, None] * T[:3, 1])
    return np.vstack([c, rim])


def pose_matrix(p):
    T = np.eye(4)
    T[:3, :3] = rotvec_to_matrix(p[3:])
    T[:3, 3] = p[:3]
    return T


def lifted(p, dz):
    p = np.array(p, dtype=float).copy()
    p[2] += dz
    return p


def clearance_at(p, cone):
    return float(cone_clearance(pad_points(pose_matrix(p)), cone).min())


def clearance_movej(q0, q1, cone):
    s = np.linspace(0.0, 1.0, PATH_SAMPLES_MOVEJ)
    P = np.vstack([pad_points(ur5_fk(q0 + k * (q1 - q0))) for k in s])
    return float(cone_clearance(P, cone).min())


def clearance_movel(p0, p1, cone):
    R = rotvec_to_matrix(p0[3:])
    frames = []
    for k in np.linspace(0.0, 1.0, PATH_SAMPLES_MOVEL):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p0[:3] + k * (p1[:3] - p0[:3])
        frames.append(pad_points(T))
    return float(cone_clearance(np.vstack(frames), cone).min())


# --------------------------------------------------------------------------- #
#                                  PLANNING                                   #
# --------------------------------------------------------------------------- #

def xela_start_pose():
    """Where execution/start_pose.py leaves the arm when 'xela' is chosen."""
    return np.asarray(apex_start_tcp_pose(
        clearance_m=START_CLEARANCE_M, rotvec=XELA_START_POSE_ROTVEC,
        default_tcp=XELA_DEFAULT_TCP, use_csv=False), dtype=float)


def plan_run(poses):
    """Every joint target the run will command, solved offline.

    One entry per pose. An entry whose hover, lifted hover or lift-off point
    cannot be solved is marked skipped, and the transit into the NEXT pose
    starts from the last pose actually visited - which is exactly what the
    run does.
    """
    start = xela_start_pose()
    q_start, _ = ur5_ik_near(start, UR5_IK_SEED)
    prev = {"pose": start, "q": q_start, "strip": None, "index": None}
    seed = UR5_IK_SEED
    plan = []
    for i, (_, row) in enumerate(poses.iterrows()):
        strip = int(row.get("strip", -1))
        hover = np.array([row["approach_x"], row["approach_y"],
                          row["approach_z"], row["approach_rx"],
                          row["approach_ry"], row["approach_rz"]], dtype=float)
        step = {"index": i, "strip": strip, "hover": hover, "ok": False}
        plan.append(step)

        q_hover, ok = ur5_ik_near(hover, seed)
        if not ok:
            step["why"] = "no IK solution at the hover"
            continue
        ring_change = prev["strip"] is None or strip != prev["strip"]
        lift = RING_CHANGE_LIFT_M if ring_change else TRANSIT_LIFT_M
        # Stand-off: back off along the pose's own press axis (tool +Z points
        # INTO the surface, so backing off is -z). The arm descends onto this
        # point and then comes in square to the surface.
        z_axis = rotvec_to_matrix(hover[3:])[:, 2]
        standoff = np.concatenate([hover[:3] - NORMAL_STANDOFF_M * z_axis,
                                   hover[3:]])
        q_above, ok_above = ur5_ik_near(lifted(standoff, lift), q_hover)
        q_up, ok_up = ur5_ik_near(lifted(prev["pose"], lift), prev["q"])
        if not (ok_above and ok_up):
            step["why"] = f"no IK solution {lift*1000:.0f} mm up"
            continue

        seed = q_hover
        step.update(ok=True, lift=lift, ring_change=ring_change,
                    q_hover=q_hover, q_above=q_above, q_up=q_up,
                    standoff=standoff,
                    from_pose=prev["pose"], from_index=prev["index"])
        prev = {"pose": hover, "q": q_hover, "strip": strip, "index": i}
    return plan


def assess_plan(plan, cone, egg_margin_mm=None):
    """Measure every transit, print the table, return True if safe to run."""
    problems, over = [], []
    rows = []
    for s in plan:
        if not s["ok"]:
            continue
        for name in ("q_hover", "q_above", "q_up"):
            if np.max(np.abs(np.degrees(s[name]))) > 360.0:
                over.append(s["index"] + 1)
                break
        top_from = lifted(s["from_pose"], s["lift"])
        top_to = lifted(s["standoff"], s["lift"])
        c_from = clearance_at(s["from_pose"], cone)
        c_hover = clearance_at(s["hover"], cone)
        c_up = clearance_movel(s["from_pose"], top_from, cone)
        c_swing = clearance_movej(s["q_up"], s["q_above"], cone)
        c_down = clearance_movel(top_to, s["standoff"], cone)
        c_in = clearance_movel(s["standoff"], s["hover"], cone)
        s.update(c_from=c_from, c_hover=c_hover, c_up=c_up, c_swing=c_swing,
                 c_down=c_down, c_in=c_in)
        rows.append(s)

        worst = min(c_up, c_swing, c_down, c_in)
        floor = min(c_from, c_hover) - DIP_TOL_MM / 1000.0
        label = f"transit into pose {s['index'] + 1}"
        if worst < 0:
            problems.append(f"{label} passes {-worst*1000:.1f} mm INSIDE "
                            "the cone")
        elif worst < floor:
            problems.append(f"{label} comes {(min(c_from, c_hover) - worst)*1000:.1f}"
                            " mm closer than its hovers")

    print("\ntransit clearance, pad to calibrated cone (mm):")
    print("  transit      ring  lift |    up   swing    down      in |  hover")
    for s in rows:
        src = "start" if s["from_index"] is None else f"{s['from_index']+1:>5}"
        print(f"  {src} -> {s['index']+1:>2}   {s['strip']:>3}  {s['lift']*1000:4.0f} |"
              f" {s['c_up']*1000:5.1f}  {s['c_swing']*1000:6.1f}  "
              f"{s['c_down']*1000:6.1f}  {s['c_in']*1000:6.1f} |  "
              f"{s['c_hover']*1000:5.1f}"
              + ("   ring change" if s["ring_change"] and s["from_index"] is not None
                 else ""))

    skipped = [s for s in plan if not s["ok"]]
    for s in skipped:
        print(f"  pose {s['index']+1}: SKIPPED - {s['why']}")

    if rows:
        worst_swing = min(rows, key=lambda s: s["c_swing"])
        worst_hover = min(rows, key=lambda s: s["c_hover"])
        print(f"\n  closest swing  : {worst_swing['c_swing']*1000:.1f} mm "
              f"(into pose {worst_swing['index']+1})")
        print(f"  closest hover  : {worst_hover['c_hover']*1000:.1f} mm "
              f"(pose {worst_hover['index']+1}, ring {worst_hover['strip']})")
        print("  -> an egg more than ~"
              f"{worst_hover['c_hover']*1000:.0f} mm larger than cone.STL at "
              "that height is already touching the pad at the hover.")
        if egg_margin_mm is not None:
            thin = [s for s in rows if s["c_hover"] * 1000 < egg_margin_mm]
            if thin:
                print(f"\n  WARNING: {len(thin)} hover(s) closer than the "
                      f"{egg_margin_mm:g} mm egg margin: "
                      f"{[s['index']+1 for s in thin]}")
                print("  Regenerate with a larger make_xela_poses.py --approach "
                      "for this egg.")

    if over:
        problems.append(f"pose(s) {over} exceed +/-360 deg joint limits")
    if problems:
        print("\n*** TRANSITS NOT SAFE:")
        for p in problems:
            print(f"    - {p}")
        return False
    print("\n  -> every transit stays at or above its hovers; none enters the cone.")
    return True


# --------------------------------------------------------------------------- #
#                                   RUNTIME                                   #
# --------------------------------------------------------------------------- #

class Recorder:
    """Baseline-relative reads plus the trajectory log (same as v1)."""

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


def send_transit(host, lift_from, lift, q_above, standoff, hover, poll):
    """Up, swing at altitude, down onto the stand-off, then in along the
    press axis - as one controller program.

    The last leg is what makes the arm meet the surface square. It is also
    safe for the same reason the vertical descent is: the stand-off sits
    further out along the outward normal than the hover, and on a convex
    phantom clearance falls monotonically as you move in along that normal,
    so nothing on this leg is closer than the hover itself.

    NB: no leading underscore in the function name. The CB2 PolyScope 1.x
    parser silently rejects identifiers like `_transit`.
    """
    up = lifted(lift_from, lift)
    legs = [f"  movel(p[{pose_str(up)}], a={A_approach_real}, "
            f"v={V_approach_real})\n",
            f"  movej([{pose_str(q_above)}], a={MOVEJ_A}, v={MOVEJ_V})\n"]
    if float(np.linalg.norm(np.asarray(standoff)[:3] - hover[:3])) > 1e-6:
        legs.append(f"  movel(p[{pose_str(standoff)}], a={A_approach_real}, "
                    f"v={V_approach_real})\n")
    legs.append(f"  movel(p[{pose_str(hover)}], a={A_approach_real}, "
                f"v={V_approach_real})\n")
    script = "def transit():\n" + "".join(legs) + "end\ntransit()\n"
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect((host, ROBOT_CMD_PORT))
    s.sendall(script.encode("ascii"))
    sleep_polling(SEND_SLEEP_S, poll)
    s.close()


def wait_arrived(reader, target, poll, timeout=TRANSIT_TIMEOUT_S):
    """Block until the TCP has reached `target` and stayed still there.

    Arrival requires the arm to have first been AWAY from the target: a
    repeat at the same pose starts on top of it, and without this the wait
    would return before the lift had begun.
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


def do_transit(rec, host, step, expected_from):
    """Run one checked transit. Refuses if the arm is not where it starts."""
    rec.phase = "transit"
    here, _ = rec.reader.latest()
    if here is None:
        raise TransitFailed("no robot pose to lift from")
    here = np.array(here, dtype=float)
    off = float(np.linalg.norm(here[:3] - expected_from[:3]))
    if off > START_TOL_M:
        raise TransitFailed(
            f"arm is {off*1000:.0f} mm from where the transit into pose "
            f"{step['index']+1} was checked from - refusing to move")
    send_transit(host, here, step["lift"], step["q_above"], step["standoff"],
                 step["hover"], rec.log)
    if not wait_arrived(rec.reader, step["hover"], rec.log):
        raise TransitFailed(
            f"arm did not settle on the hover of pose {step['index']+1} "
            f"within {TRANSIT_TIMEOUT_S:.0f} s")


def press_one(rec, host, step, expected_from, depths_mm):
    """One full touch cycle at one pose. Returns a list of result dicts."""
    reader = rec.reader
    rec.origin = None
    rec.target_mm = 0.0

    # --- transit: up, swing at altitude, straight down -------------------
    do_transit(rec, host, step, expected_from)

    # --- settle + free-air baseline --------------------------------------
    rec.phase = "settle"
    rec.baseline = None
    sleep_polling(SETTLE_S, rec.log)
    if not rec.take_baseline():
        return [{"reason": "no_xela_data"}]

    approach_pose = np.asarray(step["hover"], dtype=float)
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
    rec.origin = contact_xyz
    approach_travel = float(np.linalg.norm(
        contact_xyz - approach_pose[:3])) * 1000.0
    if approach_travel < HOVER_CONTACT_WARN_MM:
        print(f"    WARNING pose {step['index']+1}: contact after only "
              f"{approach_travel:.1f} mm - the pad was touching (or nearly) at "
              "the hover, so its baseline is suspect. This egg is larger than "
              "the grid allows for here.")

    results = []
    try:
        for d_mm in depths_mm:
            rec.phase = "press"
            rec.target_mm = d_mm
            target = np.concatenate([contact_xyz + (d_mm / 1000.0) * z_axis,
                                     approach_pose[3:]])
            state = {"reason": None}

            def depth_pred(_d=d_mm):
                _, _, peak, _total = rec.read()
                if peak is None:
                    return None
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
                break
    finally:
        # Back to the contact point, then out to the hover - which is where
        # the next transit is checked from.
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
    """Name this recording, never overwriting an existing one."""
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


def registration_matrix(args):
    """The ICP matrix the pose grid was built on - the clearance model must
    use the same one, or it measures against a cone in the wrong place."""
    reg = args.registration
    if reg is None:
        reg = "nano17" if "nano17reg" in os.path.basename(args.poses) else "xela"
    path = paths.ICP_MATRIX if reg == "nano17" else paths.ICP_MATRIX_XELA
    print(f"registration: {reg} ({os.path.basename(path)})")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses",
                    default=os.path.join(paths.DATA, "xela_poses_nano17reg.csv"),
                    help="pad-sized pose grid from make_xela_poses.py")
    ap.add_argument("--registration", choices=("nano17", "xela"),
                    help="calibration the grid was built on (default: "
                         "inferred from the pose file name)")
    ap.add_argument("--limit", type=int, help="first N poses only")
    ap.add_argument("--depth", type=float,
                    help=f"press this far past contact, in mm "
                         f"(default {PRESS_DEPTHS_MM[0]})")
    ap.add_argument("--depths",
                    help="comma-separated depths to record within one "
                         "approach, e.g. 1,2,3")
    ap.add_argument("--repeats", type=int, default=REPEATS,
                    help="full touch cycles per pose (default %(default)s)")
    ap.add_argument("--egg-margin", type=float,
                    help="warn about hovers closer than this many mm to the "
                         "CAD cone - set it to how much larger your largest "
                         "egg is")
    ap.add_argument("--check", action="store_true",
                    help="offline reachability, joint-limit and transit "
                         "clearance check. No robot, no sensor.")
    ap.add_argument("--motion-only", action="store_true",
                    help="run every checked transit onto each hover and stop "
                         "there - no descent, no press")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    depths = parse_depths(args)
    poses = pd.read_csv(args.poses)
    if args.limit:
        poses = poses.head(args.limit)

    if args.check:
        check_poses(poses, HARD_TRAVEL_CAP_MM)
    cone = load_cone_section(registration_matrix(args))
    plan = plan_run(poses)
    safe = assess_plan(plan, cone, args.egg_margin)
    if args.check:
        return
    if not safe:
        print("\nREFUSING TO RUN. Fix the transits above first "
              "(see the TRANSIT LIFT block at the top of this file).")
        return

    print(f"\nposes   : {len(poses)} from {args.poses}")
    print(f"depths  : {', '.join(f'{d:g}' for d in depths)} mm past first "
          f"contact   ({args.repeats} cycle(s) per pose)")
    print(f"lifts   : {TRANSIT_LIFT_M*1000:.0f} mm same ring, "
          f"{RING_CHANGE_LIFT_M*1000:.0f} mm ring change")
    print(f"guards  : abort a press at {MAX_PEAK_COUNTS:.0f} peak counts, "
          f"{HARD_TRAVEL_CAP_MM:.0f} mm travel cap")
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

    # The first transit was checked from the XELA start pose. Anywhere else
    # and that check says nothing about the path the arm would take.
    start = xela_start_pose()
    here, _ = reader.latest()
    off = float(np.linalg.norm(np.array(here[:3]) - start[:3]))
    if off > START_TOL_M:
        print(f"\n*** REFUSING TO RUN: the arm is {off*1000:.0f} mm from the "
              "XELA start pose the first transit was checked from.")
        print("    Run execution/start_pose.py, choose 'xela', then retry.")
        reader.stop_reading()
        xela.stop()
        return

    if args.motion_only:
        input(f"\nMOTION ONLY: running the checked transit onto each of "
              f"{len(poses)} hover(s). No descent, no press. Hand on the "
              "e-stop. Enter to start ...")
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

    n_over = 0
    try:
        for step in plan:
            i, strip = step["index"], step["strip"]
            if not step["ok"]:
                print(f"  pose {i+1}/{len(poses)}: {step['why']} - skipped")
                summary.append(summary_row(i, 0, strip, {"reason": "unsolvable"}))
                continue

            for rep in range(args.repeats):
                rec.pose_i, rec.rep = i, rep
                # rep 0 arrives from the previous pose; a repeat lifts off and
                # comes back down onto the same hover.
                expected_from = step["from_pose"] if rep == 0 else step["hover"]
                try:
                    if args.motion_only:
                        do_transit(rec, host, step, expected_from)
                        results = [{"reason": "motion_only"}]
                    else:
                        results = press_one(rec, host, step, expected_from,
                                            depths)
                except XelaStalled as e:
                    print(f"\n*** XELA STREAM STALLED: {e}")
                    print("    Stopping - without a tactile signal this would "
                          "drive blind.")
                    emergency_stop(host)
                    summary.append(summary_row(i, rep, strip,
                                               {"reason": "xela_stalled"}))
                    raise KeyboardInterrupt
                except TransitFailed as e:
                    print(f"\n*** TRANSIT STOPPED: {e}")
                    emergency_stop(host)
                    summary.append(summary_row(i, rep, strip,
                                               {"reason": "transit_failed"}))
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
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        reader.stop_reading()
        xela.stop()
        save()


if __name__ == "__main__":
    main()
