#!/usr/bin/env python3
"""Vertical-strip pose grid for the XELA pad - one strip per trial.

WHY A SECOND GENERATOR
make_xela_poses.py walks horizontal RINGS around the phantom, so a run only
becomes a complete measurement once every ring is finished. This one walks
vertical STRIPS instead - apex downward, then the next strip around - the way
generate_side_strip_poses.py does for the Nano17 tip. Each strip covers the
phantom from the apex to the height floor on its own, so one strip is one
trial and a run can be split, repeated or compared strip by strip.
make_xela_poses.py is untouched; this writes its own file.

THE PHANTOM IS A DOME, NOT A STRAIGHT CONE
Measured off surface_points_base.csv, the radius at the 0.65 height floor is
21.8 mm where a straight cone of the same base would give 10.4 mm, so the
circumference there is 137 mm, not 66 mm. Strip count follows that measured
circumference; assuming a cone would put down half the strips needed.

PAD ORIENTATION, AND WHY THE WRIST SEARCH IS NOT REUSED
normal_to_rotvec already builds the tool frame with +Y horizontal and
perpendicular to the meridian, so the pad's long (28 mm) edge lies along the
circumference and its short (24 mm) edge along the strip - which is what a
strip wants: the strip is the direction being sampled, so the pad should step
along it in its narrow direction and cover as much circumference as possible
in its wide one.

make_xela_poses.minimise_wrist searches that spin over a full turn to keep J6
neutral, which breaks the alignment: each strip would meet the surface at a
different pad angle and strips would stop being comparable. Here the spin is
restricted to the pad's own 180 deg symmetry, which leaves the footprint
exactly where it is, and the flip that keeps J6 nearer neutral is kept. That
gets consistent pad orientation AND a bounded wrist.

HEIGHT FLOOR AND THE HOLDER
The binding constraint low down is not the contact height but the pad edge,
which hangs ~14 mm past the contact point. The holder rim measured 8 mm above
the base of the egg, so this refuses to write a grid whose lowest pad corner
comes within EDGE_MARGIN_MM of that rim. At the default 0.65 floor the lowest
corner sits ~22 mm above the base, i.e. ~14 mm of rim clearance, which matches
the lowest the pad has been run by hand without touching the holder.

Usage:
    python3 make_xela_strip_poses.py
    python3 make_xela_strip_poses.py --strips 8 --spacing 10
    python3 make_xela_strip_poses.py --strip 3        # just that strip
    python3 Xela_sensor/palpation/xela_fixed_depth.py \
        --poses data/xela_strip_poses.csv --check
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
REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "pose_generation"))
sys.path.insert(0, _THIS_DIR)

import paths
from pose_utils import (approach_distance, press_distance, rotvec_to_matrix,
                        contact_to_tcp_position, approach_and_press_poses,
                        ur5_ik_near, UR5_IK_SEED,
                        MIN_ORIENTATION_TILT_DEG, MAX_ORIENTATION_TILT_DEG)
from generate_side_strip_poses import perpendicular_basis
from make_xela_poses import cone_axis, pad_corners, PAD_W_MM, PAD_L_MM

# --- sampling -------------------------------------------------------------
DEFAULT_SPACING_MM = 12.0     # step DOWN a strip; ~50% overlap of the 24 mm edge
DEFAULT_STRIP_OVERLAP = 0.15  # overlap between neighbouring strips, as a
                              # fraction of the pad's 28 mm circumferential
                              # edge. Not zero: ICP lands within ~1.4 mm and
                              # the eggs are not all the CAD shape, so butting
                              # footprints edge to edge would leave real gaps.
MIN_HEIGHT_FRACTION = 0.65    # see the module docstring - set by the holder,
                              # not by the phantom

# --- holder clearance -----------------------------------------------------
HOLDER_RIM_MM = 8.0           # measured: holder rim above the base of the egg
EDGE_MARGIN_MM = 5.0          # lowest pad corner must stay this far above it


def build(spacing_mm, n_strips, strip_overlap, surface_csv, matrix_path,
          approach_m, min_height):
    """Poses ordered strip by strip, each strip running apex -> floor."""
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
    t_lower = t_min + min_height * (t_max - t_min)
    band = t >= t_lower

    def radius_at(t_c, halfwidth):
        sel = band & (np.abs(t - t_c) < halfwidth)
        return float(np.median(radius[sel])) if sel.any() else 0.0

    # Sample heights down the strip, spaced by the pad footprint along the
    # SLANT rather than along the axis - on a tapered surface those differ,
    # and the slant is what the pad lies against. Same rule, and the same
    # resulting heights, as the ring generator.
    r_lo = radius_at(t_lower, 0.002)
    r_hi = radius_at(t_max, 0.002)
    axial = t_max - t_lower
    slant_mm = float(np.hypot(axial, r_lo - r_hi)) * 1000.0
    n_points = max(2, int(round(slant_mm / spacing_mm)) + 1)
    t_targets = np.linspace(t_max, t_lower, n_points)

    # Strip count from the measured circumference at the WIDEST sampled
    # height - the floor. Higher up the circumference shrinks, so strips
    # necessarily overlap more there; this is the height where a gap could
    # actually open.
    circumference_mm = 2 * math.pi * r_lo * 1000.0
    if n_strips is None:
        step_mm = PAD_L_MM * (1.0 - strip_overlap)
        n_strips = max(2, int(math.ceil(circumference_mm / step_mm)))
    angles = np.linspace(0.0, 360.0, n_strips, endpoint=False)

    halfwidth = max(axial / (n_points * 2), 0.002)
    rows = []
    for s, a in enumerate(angles):
        th = np.radians((a + 180) % 360 - 180)
        e_r = np.cos(th) * u + np.sin(th) * v
        e_theta = np.cross(e_r, axis)
        for j, t_c in enumerate(t_targets):
            r_c = radius_at(t_c, halfwidth)
            p = origin + t_c * axis + r_c * e_r

            # Measured normal at the nearest cloud point, projected into the
            # meridian plane and forced outward. abs() also covers the apex,
            # where the outward normal is the axis itself.
            n_meas = normals[tree.query(p)[1]]
            n_ax = abs(float(np.dot(n_meas, axis)) / np.linalg.norm(n_meas))
            n = n_ax * axis + np.sqrt(max(0.0, 1.0 - n_ax ** 2)) * e_r
            n /= np.linalg.norm(n)

            height_frac = (t_c - t_lower) / max(axial, 1e-9)
            tilt_deg = (MIN_ORIENTATION_TILT_DEG
                        + (MAX_ORIENTATION_TILT_DEG - MIN_ORIENTATION_TILT_DEG)
                        * (1.0 - height_frac))

            ap, (rx, ry, rz), pr, _ = approach_and_press_poses(
                p, n, approach_m, press_distance,
                tilt_deg=tilt_deg, y_hint=e_theta)

            rows.append({
                "strip": s + 1, "point": j + 1,
                "strip_angle_deg": round(float(a), 1),
                "tilt_deg": round(float(tilt_deg), 2),
                "x": p[0], "y": p[1], "z": p[2],
                "nx": n[0], "ny": n[1], "nz": n[2],
                "approach_x": ap[0], "approach_y": ap[1], "approach_z": ap[2],
                "approach_rx": rx, "approach_ry": ry, "approach_rz": rz,
                "press_x": pr[0], "press_y": pr[1], "press_z": pr[2],
                "press_rx": rx, "press_ry": ry, "press_rz": rz,
            })
    info = {"slant_mm": slant_mm, "n_points": n_points, "n_strips": n_strips,
            "circumference_mm": circumference_mm,
            "strip_step_mm": circumference_mm / n_strips}
    return pd.DataFrame(rows), info


def flip_wrist(out, approach_m=approach_distance):
    """Pick each pose's 180 deg pad flip to keep wrist 3 nearest neutral.

    NOT make_xela_poses.minimise_wrist: that searches the spin over a full
    turn, which lands every pose at whatever in-plane angle suits the wrist
    and leaves the pad meeting each strip differently. A 180 deg flip maps the
    rectangular pad onto itself, so the footprint is identical either way and
    the alignment with the strip survives.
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
        for c, val in zip(("approach_rx", "approach_ry", "approach_rz"), rv):
            new.at[i, c] = val
        for c, val in zip(("press_rx", "press_ry", "press_rz"), rv):
            new.at[i, c] = val
        # A spin about tool +Z leaves the tip offset alone, but rebuild the
        # positions from the new rotvec anyway so this stays correct if the
        # set of spins ever widens.
        p_surf = np.array([row["x"], row["y"], row["z"]])
        n = np.array([row["nx"], row["ny"], row["nz"]])
        n = n / np.linalg.norm(n)
        for c, val in zip(("approach_x", "approach_y", "approach_z"),
                          contact_to_tcp_position(p_surf + approach_m * n, rv)):
            new.at[i, c] = val
        for c, val in zip(("press_x", "press_y", "press_z"),
                          contact_to_tcp_position(p_surf - press_distance * n, rv)):
            new.at[i, c] = val
    return new, np.degrees(np.array(before)), np.degrees(np.array(after))


def holder_clearance(out, surface_csv):
    """Lowest pad corner over the whole grid, against the holder rim."""
    base_z = pd.read_csv(surface_csv)["z"].min()
    lowest, worst = None, None
    for _, row in out.iterrows():
        quad = pad_corners([row["x"], row["y"], row["z"]],
                           [row["press_rx"], row["press_ry"], row["press_rz"]])
        z = quad[:, 2].min()
        if lowest is None or z < lowest:
            lowest, worst = z, row
    rim_z = base_z + HOLDER_RIM_MM / 1000.0
    return {"lowest_mm": (lowest - base_z) * 1000.0,
            "margin_mm": (lowest - rim_z) * 1000.0,
            "strip": int(worst["strip"]), "point": int(worst["point"])}


def plot(out, surface_csv, info, path, show=False, holder_rim_mm=HOLDER_RIM_MM):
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
    ax.scatter(surf[:, 0], surf[:, 1], surf[:, 2], c="lightgray", s=2,
               alpha=0.25)
    for si, s in enumerate(strips):
        g = out[out["strip"] == s]
        quads = [pad_corners([row["x"], row["y"], row["z"]],
                             [row["press_rx"], row["press_ry"], row["press_rz"]])
                 for _, row in g.iterrows()]
        ax.add_collection3d(Poly3DCollection(
            quads, facecolors=colors[si], edgecolors=colors[si],
            alpha=0.13, linewidths=0.5))
        # The line through a strip's contacts is the trial it represents.
        # .to_numpy(): this matplotlib cannot take a Series in a 3D plot.
        gx, gy, gz = (g[c].to_numpy() for c in ("x", "y", "z"))
        ax.plot(gx, gy, gz, color=colors[si], lw=1.4, zorder=6)
        ax.scatter(gx, gy, gz, color=colors[si], s=20, zorder=7,
                   label=f"strip {int(s)}  ({len(g)} points)")
        # Outward normal at each contact - the press axis, and the direction
        # the arm comes in along.
        ax.quiver(gx, gy, gz,
                  g["nx"].to_numpy(), g["ny"].to_numpy(), g["nz"].to_numpy(),
                  length=0.014, linewidth=1.1, color=colors[si], zorder=8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    c = (surf.max(axis=0) + surf.min(axis=0)) / 2
    h = (surf.max(axis=0) - surf.min(axis=0)).max() / 2
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h)
    ax.set_zlim(c[2] - h, c[2] + h)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-60)
    ax.set_title(f"vertical strips, pad footprints ({PAD_W_MM:.0f} x "
                 f"{PAD_L_MM:.0f} mm)")
    ax.legend(loc="upper right", fontsize=7)

    ax2 = fig.add_subplot(132)
    ax2.scatter(surf[:, 0], surf[:, 1], c="lightgray", s=2, alpha=0.25)
    for si, s in enumerate(strips):
        g = out[out["strip"] == s]
        for _, row in g.iterrows():
            q = pad_corners([row["x"], row["y"], row["z"]],
                            [row["press_rx"], row["press_ry"], row["press_rz"]])
            ax2.fill(q[:, 0], q[:, 1], color=colors[si], alpha=0.22, lw=0.5,
                     edgecolor=colors[si])
        ax2.plot(g["x"].to_numpy(), g["y"].to_numpy(), color=colors[si],
                 lw=1.2, zorder=5)
        ax2.scatter(g["x"].to_numpy(), g["y"].to_numpy(), color=colors[si],
                    s=14, zorder=6)
        top = g.iloc[0]
        ax2.annotate(f"{int(s)}", (top["x"], top["y"]), fontsize=8,
                     color=colors[si], weight="bold",
                     xytext=(4, 4), textcoords="offset points")
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.set_aspect("equal")
    ax2.set_title("top view - strips spread around the phantom")

    # Side elevation: how far down a strip reaches, and how much room is left
    # under the pad's lowest corner. That corner, not the contact point, is
    # what reaches the holder first.
    ax3 = fig.add_subplot(133)
    base_z = surf[:, 2].min()
    cx = (surf[:, 0].min() + surf[:, 0].max()) / 2
    cy = (surf[:, 1].min() + surf[:, 1].max()) / 2
    rho = np.hypot(surf[:, 0] - cx, surf[:, 1] - cy) * 1000.0
    ax3.scatter(rho, (surf[:, 2] - base_z) * 1000.0, c="lightgray", s=2,
                alpha=0.3)
    lowest = None
    for si, s in enumerate(strips):
        g = out[out["strip"] == s]
        for _, row in g.iterrows():
            q = pad_corners([row["x"], row["y"], row["z"]],
                            [row["press_rx"], row["press_ry"], row["press_rz"]])
            qr = np.hypot(q[:, 0] - cx, q[:, 1] - cy) * 1000.0
            qz = (q[:, 2] - base_z) * 1000.0
            order = [0, 1, 2, 3, 0]
            ax3.plot(qr[order], qz[order], color=colors[si], lw=0.8, alpha=0.75)
            lowest = qz.min() if lowest is None else min(lowest, qz.min())
        ax3.scatter(np.hypot(g["x"].to_numpy() - cx, g["y"].to_numpy() - cy) * 1000.0,
                    (g["z"].to_numpy() - base_z) * 1000.0,
                    color=colors[si], s=16, zorder=6)
    ax3.axhline(0.0, color="0.4", lw=1.2)
    ax3.axhspan(0.0, holder_rim_mm, color="tab:red", alpha=0.18)
    ax3.axhline(holder_rim_mm, color="tab:red", lw=1.4,
                label=f"holder rim ({holder_rim_mm:.0f} mm)")
    ax3.axhline(lowest, color="tab:green", lw=1.4, ls="--",
                label=f"lowest pad corner ({lowest:.0f} mm)")
    ax3.annotate("", xy=(2, holder_rim_mm), xytext=(2, lowest),
                 arrowprops=dict(arrowstyle="<->", color="tab:green", lw=1.2))
    ax3.text(4, (holder_rim_mm + lowest) / 2,
             f"{lowest - holder_rim_mm:.0f} mm clearance",
             color="tab:green", fontsize=9, va="center")
    ax3.set_xlabel("distance from the axis (mm)")
    ax3.set_ylabel("height above the base of the egg (mm)")
    ax3.set_title("side view - pad edge against the holder")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.set_xlim(left=0)

    fig.suptitle(
        f"XELA vertical-strip grid - {info['n_strips']} strips x "
        f"{info['n_points']} points = {len(out)} poses   |   "
        f"strip pitch {info['strip_step_mm']:.1f} mm on a {PAD_L_MM:.0f} mm "
        f"pad edge ({100*(1-info['strip_step_mm']/PAD_L_MM):.0f}% overlap)")

    os.makedirs(paths.FIGURES, exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"saved plot -> {path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spacing", type=float, default=DEFAULT_SPACING_MM,
                    help="step DOWN a strip, mm (default %(default)s)")
    ap.add_argument("--strips", type=int,
                    help="number of strips (default: from the measured "
                         "circumference and the pad's long edge)")
    ap.add_argument("--overlap", type=float, default=DEFAULT_STRIP_OVERLAP,
                    help="overlap between neighbouring strips as a fraction "
                         "of the pad's long edge (default %(default)s)")
    ap.add_argument("--strip", type=int,
                    help="write only this strip (1-based) - one trial per file")
    ap.add_argument("--min-height", type=float, default=MIN_HEIGHT_FRACTION,
                    help="height floor as a fraction of phantom height "
                         "(default %(default)s)")
    ap.add_argument("--approach", type=float, default=10.0,
                    help="hover stand-off above the surface, mm")
    ap.add_argument("--holder-rim", type=float, default=HOLDER_RIM_MM,
                    help="holder rim height above the base of the egg, mm "
                         "(default %(default)s, measured)")
    ap.add_argument("--xela", action="store_true",
                    help="use the XELA-probed registration instead of the "
                         "Nano17 one")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.xela:
        surface, matrix = paths.SURFACE_POINTS_BASE_XELA, paths.ICP_MATRIX_XELA
        default_out = os.path.join(paths.DATA, "xela_strip_poses_xelareg.csv")
    else:
        surface, matrix = paths.SURFACE_POINTS_BASE, paths.ICP_MATRIX
        default_out = os.path.join(paths.DATA, "xela_strip_poses.csv")
    if a.out is None:
        a.out = default_out

    print(f"registration: {os.path.basename(surface)}")
    out, info = build(a.spacing, a.strips, a.overlap, surface, matrix,
                      a.approach / 1000.0, a.min_height)

    print(f"phantom      : usable slant {info['slant_mm']:.1f} mm, "
          f"circumference at the floor {info['circumference_mm']:.1f} mm")
    print(f"grid         : {info['n_strips']} strips x {info['n_points']} "
          f"points = {len(out)} poses")
    print(f"strip pitch  : {info['strip_step_mm']:.1f} mm between strips, "
          f"pad edge {PAD_L_MM:.0f} mm -> "
          f"{100*(1-info['strip_step_mm']/PAD_L_MM):.0f}% overlap at the floor")
    print(f"point pitch  : {a.spacing:.1f} mm down a strip, pad edge "
          f"{PAD_W_MM:.0f} mm -> {100*(1-a.spacing/PAD_W_MM):.0f}% overlap")
    for s, g in out.groupby("strip"):
        print(f"  strip {int(s):>2} @ {g['strip_angle_deg'].iloc[0]:6.1f} deg : "
              f"z " + "  ".join(f"{z*1000:.1f}" for z in g["z"]) + " mm")

    print("\naligning the pad flip to keep wrist 3 neutral ...")
    out, j6_before, j6_after = flip_wrist(out, a.approach / 1000.0)
    if len(j6_before) and len(j6_after):
        # What the cable actually sees is how far J6 gets from where it
        # started - its RANGE and its net rotation. Total travel can be large
        # while the wrist only rocks back and forth inside a narrow band,
        # which winds nothing up.
        span = j6_after.max() - j6_after.min()
        print(f"  J6 range  : {j6_before.min():8.1f}..{j6_before.max():7.1f} -> "
              f"{j6_after.min():7.1f}..{j6_after.max():6.1f} deg "
              f"(span {span:.0f} deg)")
        print(f"  J6 net    : {j6_before[-1]-j6_before[0]:+8.0f} -> "
              f"{j6_after[-1]-j6_after[0]:+7.0f} deg "
              f"({abs(j6_after[-1]-j6_after[0])/360:.2f} turns of cable wind-up)")

    clear = holder_clearance(out, surface)
    print(f"\nholder       : rim {a.holder_rim:.0f} mm above the base of the egg")
    print(f"lowest pad corner: {clear['lowest_mm']:.1f} mm above the base "
          f"(strip {clear['strip']}, point {clear['point']}) -> "
          f"{clear['margin_mm']:.1f} mm of rim clearance")
    if clear["margin_mm"] < EDGE_MARGIN_MM:
        print(f"\n*** REFUSING TO WRITE: the pad edge comes within "
              f"{clear['margin_mm']:.1f} mm of the holder rim, under the "
              f"{EDGE_MARGIN_MM:.0f} mm margin.")
        print("    Raise --min-height. A ring that touches the holder reads "
              "as a very stiff specimen\n    and quietly contaminates the "
              "whole trial.")
        return

    if a.strip is not None:
        out = out[out["strip"] == a.strip]
        if out.empty:
            print(f"\nno strip {a.strip} in this grid "
                  f"(1..{info['n_strips']})")
            return
        stem, ext = os.path.splitext(a.out)
        a.out = f"{stem}_strip{a.strip}{ext}"
        print(f"\nwriting strip {a.strip} only ({len(out)} poses)")

    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return

    out.to_csv(a.out, index=False)
    print(f"\nwrote {len(out)} poses -> {a.out}")
    if not a.no_plot:
        plot(out, surface, info,
             os.path.join(paths.FIGURES, "xela_strip_poses.png"), a.show,
             a.holder_rim)

    print("\nCheck reachability and transit clearance, then run:")
    print(f"  python3 Xela_sensor/palpation/xela_fixed_depth.py "
          f"--poses {a.out} --check")


if __name__ == "__main__":
    main()
