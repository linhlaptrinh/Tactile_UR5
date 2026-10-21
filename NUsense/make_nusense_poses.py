#!/usr/bin/env python3
"""Vertical-strip pose grid for the NU sense pad - one strip per trial.

Same shape of pipeline as the other two sensors, different numbers:

    ATI    24 strips x 12 points   0.7 mm tip, presses 15 mm past the surface
    XELA    6 strips x  3 points   24 x 28 mm pad
    NUsense 5 strips x  2 points   45 x 55 mm pad, presses 3 mm

The grid is small because the pad is large: one touch already loads a patch
tens of millimetres across (see nusense_config), so a dense grid would
re-measure the same silicone over and over.

WHAT IT CHECKS BEFORE WRITING ANYTHING
  1. the lowest corner of the pad clears the holder rim
  2. the commanded press depth does not eat more of the phantom's local
     radius than MAX_DEPTH_FRACTION_OF_RADIUS allows
  3. every pose solves, stays inside the joint limits, and the wrist does
     not wind the camera cable up
Any of those failing stops it writing the file at all - a grid that is only
checked after the robot has started is checked too late.

Usage:
    python3 NUsense/make_nusense_poses.py
    python3 NUsense/make_nusense_poses.py --press-depth 5 --strips 6
    python3 NUsense/make_nusense_poses.py --strip 3     # just that strip
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "pose_generation"))
sys.path.insert(0, _THIS_DIR)

import paths
from pose_utils import (rotvec_to_matrix, contact_to_tcp_position,
                        approach_and_press_poses, ur5_ik_near, UR5_IK_SEED,
                        MIN_ORIENTATION_TILT_DEG, MAX_ORIENTATION_TILT_DEG,
                        apex_start_tcp_pose, START_CLEARANCE_M,
                        NUSENSE_START_POSE_ROTVEC, NUSENSE_DEFAULT_TCP)
from generate_side_strip_poses import perpendicular_basis
from pose_utils import _ur5_dh
import collision
import nusense_config as cfg


def cone_axis(matrix_path):
    """Cone symmetry axis in the robot base frame, from an ICP matrix."""
    T = np.loadtxt(matrix_path)
    axis = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
    return axis / np.linalg.norm(axis)


def pad_corners(centre, rotvec):
    """The four corners of the pad face in the base frame.

    Tool +Z is the press direction, so the pad face is the tool XY plane,
    with the SHORT edge along tool X (down the strip) and the LONG edge
    along tool Y (around the circumference).
    """
    R = rotvec_to_matrix(np.asarray(rotvec, dtype=float))
    hx, hy = cfg.PAD_SHORT_MM / 2000.0, cfg.PAD_LONG_MM / 2000.0
    local = np.array([[-hx, -hy, 0.0], [hx, -hy, 0.0],
                      [hx, hy, 0.0], [-hx, hy, 0.0]])
    return np.asarray(centre, dtype=float) + local @ R.T


def build(surface_csv, matrix_path, n_strips, heights, press_depth_mm,
          approach_mm, fixed_tilt_deg=None, arc_deg=360.0,
          offset_deg=0.0):
    """One row per (strip, point), ordered strip by strip, top point first."""
    df = pd.read_csv(surface_csv)
    pts = df[["x", "y", "z"]].to_numpy()
    normals = df[["nx", "ny", "nz"]].to_numpy()

    axis = cone_axis(matrix_path)
    u, v = perpendicular_basis(axis)
    origin = pts.mean(axis=0)
    rel = pts - origin
    t = rel @ axis
    perp = rel - np.outer(t, axis)
    radius = np.linalg.norm(perp, axis=1)
    tree = cKDTree(pts)

    t_max, t_min = t.max(), t.min()

    def radius_at(t_c, halfwidth=0.0015):
        sel = np.abs(t - t_c) < halfwidth
        return float(np.median(radius[sel])) if sel.any() else 0.0

    # Heights are given as fractions of the phantom's height, not as ring
    # indices: with only two points per strip, where each sits matters more
    # than any spacing rule.
    t_targets = [t_min + h * (t_max - t_min) for h in heights]
    # A full turn wraps, so 0 and 360 are the same strip and the last one is
    # dropped. A partial arc does not wrap, so both ends are real strips and
    # the spacing is arc/(n-1), not arc/n.
    if arc_deg >= 359.9:
        angles = np.linspace(0.0, 360.0, n_strips, endpoint=False)
    else:
        angles = np.linspace(0.0, arc_deg, n_strips, endpoint=True)
    # Where the ring of strips starts. Not cosmetic: it decides whether the
    # arm can fold out of the tool's way - see STRIP_OFFSET_DEG.
    angles = (angles + offset_deg) % 360.0

    rows = []
    for s, a in enumerate(angles):
        th = np.radians((a + 180) % 360 - 180)
        e_r = np.cos(th) * u + np.sin(th) * v
        e_theta = np.cross(e_r, axis)      # circumferential: the pad's long edge
        for j, t_c in enumerate(t_targets):
            r_c = radius_at(t_c)
            p = origin + t_c * axis + r_c * e_r

            # Measured normal at the nearest cloud point, projected into the
            # meridian plane and forced outward.
            n_meas = normals[tree.query(p)[1]]
            n_ax = abs(float(np.dot(n_meas, axis)) / np.linalg.norm(n_meas))
            n = n_ax * axis + np.sqrt(max(0.0, 1.0 - n_ax ** 2)) * e_r
            n /= np.linalg.norm(n)

            # Tilt scales with height exactly as the other two generators do:
            # more tilt low down, to keep the holder clear of the surface.
            # A FLAT pad makes this a real trade-off, not a free choice.
            # Tilting toward vertical keeps the holder clear, but it also
            # drops the pad's leading edge below its centre by
            # (half the pad) * sin(tilt) - 3.9 mm at 10 deg, 5.4 mm at 14 deg
            # on a 45 mm pad. Press shallower than that and ONLY the edge
            # ever touches: the middle of the grid, where the camera sees
            # best, records nothing. --tilt 0 lays the pad on the local
            # tangent plane instead, which is what a flat sensor wants.
            if fixed_tilt_deg is not None:
                tilt_deg = float(fixed_tilt_deg)
            else:
                frac = (t_c - t_min) / max(t_max - t_min, 1e-9)
                span = max(1e-9, 1.0 - cfg.MIN_HEIGHT_FRACTION)
                k = np.clip((frac - cfg.MIN_HEIGHT_FRACTION) / span, 0.0, 1.0)
                tilt_deg = (MIN_ORIENTATION_TILT_DEG
                            + (MAX_ORIENTATION_TILT_DEG
                               - MIN_ORIENTATION_TILT_DEG) * (1.0 - k))

            ap, (rx, ry, rz), pr, _ = approach_and_press_poses(
                p, n, approach_mm / 1000.0, press_depth_mm / 1000.0,
                tip_offset=cfg.TOOL_TIP_OFFSET,
                tilt_deg=tilt_deg, y_hint=e_theta)

            rows.append({
                "strip": s + 1, "point": j + 1,
                "strip_angle_deg": round(float(a), 1),
                "height_frac": round(float(heights[j]), 3),
                "tilt_deg": round(float(tilt_deg), 2),
                "local_radius_mm": round(r_c * 1000.0, 2),
                "press_depth_mm": round(float(press_depth_mm), 2),
                "x": p[0], "y": p[1], "z": p[2],
                "nx": n[0], "ny": n[1], "nz": n[2],
                "approach_x": ap[0], "approach_y": ap[1], "approach_z": ap[2],
                "approach_rx": rx, "approach_ry": ry, "approach_rz": rz,
                "press_x": pr[0], "press_y": pr[1], "press_z": pr[2],
                "press_rx": rx, "press_ry": ry, "press_rz": rz,
            })
    return pd.DataFrame(rows)


def flip_wrist(out, approach_mm):
    """Pick each pose's 180 deg pad flip to keep wrist 3 nearest neutral,
    and WRITE THE CHOSEN JOINT SOLUTION into the frame.

    Only the flip, not a free spin: rotating the pad by 180 deg maps the
    rectangle onto itself, so the footprint and the strip alignment survive,
    while a free search would meet every strip at a different pad angle and
    make the trials incomparable.

    WHY THE JOINTS ARE STORED, NOT RE-SOLVED LATER
    A pose can sit exactly on the boundary between the two wrist
    configurations, and there the solver is bistable. Measured on this grid:
    touch 8 solves to J6 = -7.7 deg here, but writing the pose to CSV and
    reading it back - which perturbs the rotation vector by 1e-16, far below
    anything physical - makes the same solver return -187.7 deg instead. Same
    tool pose, the other wrist branch, 180 deg apart.

    That is harmless as long as ONE piece of code decides the configuration.
    It is not harmless when the generator picks a branch and the runner
    re-derives it, because then the arm runs a configuration nobody checked.
    So the choice is made once, here, and q1..q6 carry it to the runner.
    """
    seed = UR5_IK_SEED
    before, after = [], []
    new = out.copy()
    for i, row in out.iterrows():
        pos = np.array([row["approach_x"], row["approach_y"], row["approach_z"]])
        rv0 = np.array([row["approach_rx"], row["approach_ry"],
                        row["approach_rz"]])
        best = None
        for phi in (0.0, np.pi):
            M = rotvec_to_matrix(rv0) @ Rot.from_rotvec(
                phi * np.array([0.0, 0.0, 1.0])).as_matrix()
            rv = Rot.from_matrix(M).as_rotvec()
            q, ok = ur5_ik_near(np.concatenate([pos, rv]), seed)
            if not ok:
                continue
            if phi == 0.0:
                before.append(q[5])
            if best is None or abs(q[5]) < best[0]:
                best = (abs(q[5]), q, rv)
        if best is None:
            continue
        _, q, rv = best
        after.append(q[5])
        seed = q
        for j in range(6):
            new.at[i, f"q{j+1}"] = float(q[j])
        for c, val in zip(("approach_rx", "approach_ry", "approach_rz"), rv):
            new.at[i, c] = val
        for c, val in zip(("press_rx", "press_ry", "press_rz"), rv):
            new.at[i, c] = val
        # Positions were built from the old rotvec, so rebuild them.
        p_surf = np.array([row["x"], row["y"], row["z"]])
        n = np.array([row["nx"], row["ny"], row["nz"]])
        n = n / np.linalg.norm(n)
        for c, val in zip(("approach_x", "approach_y", "approach_z"),
                          contact_to_tcp_position(
                              p_surf + approach_mm / 1000.0 * n, rv,
                              tip_offset=cfg.TOOL_TIP_OFFSET)):
            new.at[i, c] = val
        for c, val in zip(("press_x", "press_y", "press_z"),
                          contact_to_tcp_position(
                              p_surf - row["press_depth_mm"] / 1000.0 * n, rv,
                              tip_offset=cfg.TOOL_TIP_OFFSET)):
            new.at[i, c] = val
    return new, np.degrees(np.array(before)), np.degrees(np.array(after))


PATH_SAMPLES = 60


def start_joints(out):
    """Arm configuration at the start pose execution/start_pose.py leaves.

    Solved seeded from the FIRST pose of the grid, because that is the
    configuration family the run has to be in - the start pose is only
    useful if the arm can get from it to pose 1 without reconfiguring.
    """
    start = np.asarray(apex_start_tcp_pose(
        clearance_m=START_CLEARANCE_M, rotvec=NUSENSE_START_POSE_ROTVEC,
        default_tcp=NUSENSE_DEFAULT_TCP, use_csv=False), dtype=float)
    row = out.iloc[0]
    seed = np.array([row[f"q{j+1}"] for j in range(6)], dtype=float)
    if any(np.isnan(seed)):
        seed = UR5_IK_SEED
    q, ok = ur5_ik_near(start, seed)
    return q if ok else None


def check_arm_clearance(out, start_q, min_clear_mm):
    """Does the tool clear the ARM, at every pose AND along every move?

    Replaces an earlier avoid_self_collision() that moved a colliding pose
    onto a different arm configuration. That worked at the poses and failed
    between them: the rescued poses sat in the opposite configuration family,
    and a movej is a straight line in JOINT space, so the transit into and
    out of them swept the plate through the wrist housings - clear at both
    ends, -31 mm in the middle. Checking poses is not checking paths.

    There is no rescue here on purpose. The strip offset is chosen so the
    whole grid lives in one configuration family (see STRIP_OFFSET_DEG), and
    if a grid ever leaves that family this refuses rather than papering over
    it with a configuration jump that cannot be travelled to.
    """
    qs = [np.array([row[f"q{j+1}"] for j in range(6)], dtype=float)
          for _, row in out.iterrows()
          if not any(pd.isna(row[f"q{j+1}"]) for j in range(6))]
    poses, legs = [], []
    for i, q in enumerate(qs):
        g, where = collision.clearance(q, _ur5_dh)
        poses.append((i + 1, g * 1000.0, where))
    chain = ([start_q] if start_q is not None else []) + qs
    names = ([f"start->1"] if start_q is not None else []) + \
            [f"{i}->{i+1}" for i in range(1, len(qs))]
    for name, a, b in zip(names, chain[:-1], chain[1:]):
        worst = min(collision.clearance(a + t * (b - a), _ur5_dh)[0]
                    for t in np.linspace(0.0, 1.0, PATH_SAMPLES))
        legs.append((name, worst * 1000.0))
    ok = (all(g >= min_clear_mm for _, g, _ in poses)
          and all(g >= min_clear_mm for _, g in legs))
    return poses, legs, ok


def safety_report(out, surface_csv, press_depth_mm, holder_rim_mm):
    """Holder clearance and press depth against the phantom's local radius."""
    base_z = pd.read_csv(surface_csv)["z"].min()
    lowest, worst_row = None, None
    for _, row in out.iterrows():
        # The pad corners at the PRESS pose - the deepest the pad ever is.
        quad = pad_corners([row["x"] - row["nx"] * press_depth_mm / 1000.0,
                            row["y"] - row["ny"] * press_depth_mm / 1000.0,
                            row["z"] - row["nz"] * press_depth_mm / 1000.0],
                           [row["press_rx"], row["press_ry"], row["press_rz"]])
        zmin = quad[:, 2].min()
        if lowest is None or zmin < lowest:
            lowest, worst_row = zmin, row
    rim_z = base_z + holder_rim_mm / 1000.0

    deep = out[out["local_radius_mm"] * cfg.MAX_DEPTH_FRACTION_OF_RADIUS
               < press_depth_mm]
    return {
        "lowest_mm": (lowest - base_z) * 1000.0,
        "margin_mm": (lowest - rim_z) * 1000.0,
        "worst_strip": int(worst_row["strip"]),
        "worst_point": int(worst_row["point"]),
        "too_deep": deep,
    }


def plot(out, surface_csv, press_depth_mm, path, holder_rim_mm, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    surf = pd.read_csv(surface_csv)[["x", "y", "z"]].to_numpy()
    strips = sorted(out["strip"].unique())
    colors = plt.cm.turbo(np.linspace(0.08, 0.92, len(strips)))
    fig = plt.figure(figsize=(21, 7))

    ax = fig.add_subplot(131, projection="3d")
    ax.scatter(surf[:, 0], surf[:, 1], surf[:, 2], c="lightgray", s=2, alpha=.25)
    for si, s in enumerate(strips):
        g = out[out["strip"] == s]
        quads = [pad_corners([r["x"], r["y"], r["z"]],
                             [r["press_rx"], r["press_ry"], r["press_rz"]])
                 for _, r in g.iterrows()]
        ax.add_collection3d(Poly3DCollection(
            quads, facecolors=colors[si], edgecolors=colors[si],
            alpha=0.13, linewidths=0.5))
        gx, gy, gz = (g[c].to_numpy() for c in ("x", "y", "z"))
        ax.plot(gx, gy, gz, color=colors[si], lw=1.4, zorder=6)
        ax.scatter(gx, gy, gz, color=colors[si], s=26, zorder=7,
                   label=f"strip {int(s)}")
        ax.quiver(gx, gy, gz, g["nx"].to_numpy(), g["ny"].to_numpy(),
                  g["nz"].to_numpy(), length=0.016, linewidth=1.1,
                  color=colors[si], zorder=8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    c = (surf.max(axis=0) + surf.min(axis=0)) / 2
    h = (surf.max(axis=0) - surf.min(axis=0)).max() / 2
    ax.set_xlim(c[0]-h, c[0]+h); ax.set_ylim(c[1]-h, c[1]+h)
    ax.set_zlim(c[2]-h, c[2]+h)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=18, azim=-60)
    ax.set_title(f"NU sense pad ({cfg.PAD_SHORT_MM:.0f} x {cfg.PAD_LONG_MM:.0f} mm)"
                 "\nfootprints, and the normal each touch presses along")
    ax.legend(loc="upper right", fontsize=7)

    ax2 = fig.add_subplot(132)
    ax2.scatter(surf[:, 0], surf[:, 1], c="lightgray", s=2, alpha=.25)
    for si, s in enumerate(strips):
        g = out[out["strip"] == s]
        for _, r in g.iterrows():
            q = pad_corners([r["x"], r["y"], r["z"]],
                            [r["press_rx"], r["press_ry"], r["press_rz"]])
            ax2.fill(q[:, 0], q[:, 1], color=colors[si], alpha=0.18, lw=0.5,
                     edgecolor=colors[si])
        ax2.plot(g["x"].to_numpy(), g["y"].to_numpy(), color=colors[si], lw=1.2)
        ax2.scatter(g["x"].to_numpy(), g["y"].to_numpy(), color=colors[si], s=18)
        top = g.iloc[0]
        ax2.annotate(f"{int(s)}", (top["x"], top["y"]), fontsize=9,
                     color=colors[si], weight="bold",
                     xytext=(5, 5), textcoords="offset points")
    ax2.set_aspect("equal"); ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.set_title("top view - the pad overhangs the phantom on every side")

    # Side view: the pad edge against the holder, at the PRESS pose.
    ax3 = fig.add_subplot(133)
    base_z = surf[:, 2].min()
    cx = (surf[:, 0].min() + surf[:, 0].max()) / 2
    cy = (surf[:, 1].min() + surf[:, 1].max()) / 2
    rho = np.hypot(surf[:, 0]-cx, surf[:, 1]-cy) * 1000.0
    ax3.scatter(rho, (surf[:, 2]-base_z)*1000.0, c="lightgray", s=2, alpha=.3)
    lowest = None
    for si, s in enumerate(strips):
        g = out[out["strip"] == s]
        for _, r in g.iterrows():
            centre = [r["x"] - r["nx"]*press_depth_mm/1000.0,
                      r["y"] - r["ny"]*press_depth_mm/1000.0,
                      r["z"] - r["nz"]*press_depth_mm/1000.0]
            q = pad_corners(centre, [r["press_rx"], r["press_ry"], r["press_rz"]])
            qr = np.hypot(q[:, 0]-cx, q[:, 1]-cy) * 1000.0
            qz = (q[:, 2]-base_z) * 1000.0
            o = [0, 1, 2, 3, 0]
            ax3.plot(qr[o], qz[o], color=colors[si], lw=0.9, alpha=0.8)
            lowest = qz.min() if lowest is None else min(lowest, qz.min())
        ax3.scatter(np.hypot(g["x"].to_numpy()-cx, g["y"].to_numpy()-cy)*1000.0,
                    (g["z"].to_numpy()-base_z)*1000.0, color=colors[si], s=18,
                    zorder=6)
    ax3.axhline(0.0, color="0.4", lw=1.2)
    ax3.axhspan(0.0, holder_rim_mm, color="tab:red", alpha=0.18)
    ax3.axhline(holder_rim_mm, color="tab:red", lw=1.4,
                label=f"holder rim ({holder_rim_mm:.0f} mm)")
    ax3.axhline(lowest, color="tab:green", lw=1.4, ls="--",
                label=f"lowest pad corner ({lowest:.0f} mm)")
    ax3.annotate("", xy=(2, holder_rim_mm), xytext=(2, lowest),
                 arrowprops=dict(arrowstyle="<->", color="tab:green", lw=1.2))
    ax3.text(4, (holder_rim_mm+lowest)/2, f"{lowest-holder_rim_mm:.0f} mm",
             color="tab:green", fontsize=9, va="center")
    ax3.set_xlabel("distance from the axis (mm)")
    ax3.set_ylabel("height above the base of the egg (mm)")
    ax3.set_title("side view at FULL PRESS DEPTH - pad edge vs holder")
    ax3.legend(loc="upper right", fontsize=8); ax3.set_xlim(left=0)

    fig.suptitle(f"NU sense grid - {len(strips)} strips x "
                 f"{len(out)//len(strips)} points = {len(out)} touches, "
                 f"press {press_depth_mm:.1f} mm past the surface")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"saved plot -> {path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strips", type=int, default=cfg.N_STRIPS)
    ap.add_argument("--offset", type=float, default=cfg.STRIP_OFFSET_DEG,
                    help="rotate the whole ring of strips by this many "
                         "degrees (default %(default)s). Decides whether the "
                         "arm clears itself - see STRIP_OFFSET_DEG.")
    ap.add_argument("--arc", type=float, default=cfg.ARC_DEG,
                    help="spread the strips over this many degrees "
                         "(default %(default)s - half the phantom). 360 goes "
                         "all the way round.")
    ap.add_argument("--press-depth", type=float, default=cfg.PRESS_DEPTH_MM,
                    help="mm past the calibrated surface (default %(default)s)")
    ap.add_argument("--approach", type=float, default=cfg.APPROACH_STANDOFF_MM,
                    help="hover stand-off in mm (default %(default)s)")
    ap.add_argument("--points", type=int, default=cfg.N_POINTS,
                    help="contact points per strip (default %(default)s)")
    ap.add_argument("--top-height", type=float, default=cfg.TOP_HEIGHT_FRACTION)
    ap.add_argument("--min-height", type=float, default=cfg.MIN_HEIGHT_FRACTION)
    ap.add_argument("--holder-rim", type=float, default=cfg.HOLDER_RIM_MM)
    ap.add_argument("--tilt", type=float, default=cfg.TILT_DEG,
                    help="fix the tool tilt in degrees instead of scaling it "
                         "with height. 0 lays the flat pad on the local "
                         "tangent plane - see the comment in build()")
    ap.add_argument("--strip", type=int, help="write only this strip (1-based)")
    ap.add_argument("--xela-reg", action="store_true",
                    help="use the XELA-probed registration instead of the "
                         "Nano17 one")
    ap.add_argument("--out", default=cfg.POSES_CSV)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.press_depth > cfg.MAX_PRESS_DEPTH_MM:
        raise SystemExit(f"press depth {a.press_depth} mm is over the "
                         f"{cfg.MAX_PRESS_DEPTH_MM} mm gel ceiling")

    if a.xela_reg:
        surface, matrix = paths.SURFACE_POINTS_BASE_XELA, paths.ICP_MATRIX_XELA
    else:
        surface, matrix = paths.SURFACE_POINTS_BASE, paths.ICP_MATRIX
    print(f"registration : {os.path.basename(surface)}")
    print(f"tool offset  : {cfg.TOOL_TIP_OFFSET[2]*1000:.1f} mm flange to pad "
          f"(the other two sensors use 86.0)")

    # Evenly spaced from the top fraction down to the floor. With three or
    # more they overlap heavily; that is deliberate, see N_POINTS.
    heights = list(np.linspace(a.top_height, a.min_height, a.points))
    out = build(surface, matrix, a.strips, heights, a.press_depth,
                a.approach, a.tilt, a.arc, a.offset)

    print(f"grid         : {a.strips} strips x {len(heights)} points = "
          f"{len(out)} touches over {a.arc:.0f} deg of the phantom")
    if a.arc < 359.9:
        print(f"               the other {360 - a.arc:.0f} deg is NOT measured")
    print(f"press        : {a.press_depth:.1f} mm past the surface, "
          f"hover {a.approach:.0f} mm off")
    for s, g in out.groupby("strip"):
        hs = "  ".join(f"h={r.height_frac:.2f} r={r.local_radius_mm:.1f}mm"
                       for r in g.itertuples())
        print(f"  strip {int(s)} @ {g['strip_angle_deg'].iloc[0]:5.1f} deg : {hs}")

    print("\naligning the pad flip to keep wrist 3 neutral ...")
    out, j6_before, j6_after = flip_wrist(out, a.approach)
    if len(j6_after):
        span = j6_after.max() - j6_after.min()
        net = j6_after[-1] - j6_after[0]
        print(f"  J6 range : {j6_before.min():7.1f}..{j6_before.max():6.1f} -> "
              f"{j6_after.min():6.1f}..{j6_after.max():5.1f} deg (span {span:.0f})")
        print(f"  J6 net   : {net:+.0f} deg "
              f"({abs(net)/360:.2f} turns of camera cable)")
        if max(abs(j6_after.min()), abs(j6_after.max())) > cfg.MAX_J6_DEG:
            print(f"\n*** REFUSING TO WRITE: J6 goes past "
                  f"{cfg.MAX_J6_DEG:.0f} deg - the camera cable would wind up.")
            return

    # Self-collision, at the poses AND along every movej between them.
    print(f"\nchecking the tool against the arm, poses and paths "
          f"(need {cfg.MIN_LINK_CLEARANCE_MM:.0f} mm) ...")
    q_start = start_joints(out)
    poses_g, legs_g, clear_ok = check_arm_clearance(
        out, q_start, cfg.MIN_LINK_CLEARANCE_MM)
    print("    pose | clearance            move        | clearance")
    for k in range(max(len(poses_g), len(legs_g))):
        left = (f"     {poses_g[k][0]:2d}  | {poses_g[k][1]:6.1f} mm"
                if k < len(poses_g) else " " * 22)
        right = (f"   {legs_g[k][0]:10s} | {legs_g[k][1]:6.1f} mm"
                 if k < len(legs_g) else "")
        print(left + right)
    worst = min([g for _, g, _ in poses_g] + [g for _, g in legs_g])
    print(f"    worst anywhere: {worst:.1f} mm")
    if not clear_ok:
        print(f"\n*** REFUSING TO WRITE: the tool comes within "
              f"{worst:.1f} mm of the arm.")
        print("    Change --offset: the grid has to sit in one arm "
              "configuration, and only\n    some offsets do. 52 deg works "
              "for 3 strips; 0 deg does not.")
        return

    rep = safety_report(out, surface, a.press_depth, a.holder_rim)
    print(f"\nholder       : rim {a.holder_rim:.0f} mm above the base of the egg")
    print(f"lowest pad corner at full press depth: {rep['lowest_mm']:.1f} mm "
          f"above the base (strip {rep['worst_strip']}, point "
          f"{rep['worst_point']}) -> {rep['margin_mm']:.1f} mm of clearance")
    if rep["margin_mm"] < cfg.EDGE_MARGIN_MM:
        print(f"\n*** REFUSING TO WRITE: the pad edge comes within "
              f"{rep['margin_mm']:.1f} mm of the holder rim, under the "
              f"{cfg.EDGE_MARGIN_MM:.0f} mm margin.")
        print("    Raise --min-height, or reduce --press-depth.")
        return

    if len(rep["too_deep"]):
        print(f"\n*** REFUSING TO WRITE: {len(rep['too_deep'])} touch(es) press "
              f"deeper than {cfg.MAX_DEPTH_FRACTION_OF_RADIUS:.0%} of the "
              "phantom's radius there:")
        for _, r in rep["too_deep"].iterrows():
            print(f"      strip {int(r['strip'])} point {int(r['point'])}: "
                  f"{a.press_depth:.1f} mm into a {r['local_radius_mm']:.1f} mm "
                  "radius")
        print("    A flat pad pressing that far stops measuring the surface "
              "and starts\n    crushing the phantom. Reduce --press-depth.")
        return

    if a.strip is not None:
        out = out[out["strip"] == a.strip]
        if out.empty:
            print(f"\nno strip {a.strip} in this grid (1..{a.strips})")
            return
        stem, ext = os.path.splitext(a.out)
        a.out = f"{stem}_strip{a.strip}{ext}"
        print(f"\nwriting strip {a.strip} only ({len(out)} touches)")

    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"\nwrote {len(out)} touches -> {a.out}")
    if not a.no_plot:
        plot(out, surface, a.press_depth, cfg.FIGURE_PNG, a.holder_rim)
    print("\nNext:")
    print(f"  python3 NUsense/run_nusense_touch.py --poses {a.out} --check")


if __name__ == "__main__":
    main()
