#!/usr/bin/env python3
"""Does the NU sense tool hit the robot's own arm?

WHY THIS FILE EXISTS
Nothing in this repository checked self-collision until a run stopped 2 mm
short of driving the adapter plate into the Wrist 2 housing. It had never
mattered before: the ATI indenter is a 0.7 mm point and the XELA pad reaches
18 mm from the tool axis, both of which hide inside the wrist's own
silhouette. The NU sense adapter plate is 99.5 mm square, so its corners
reach 70 mm from the axis - well outside the wrist - and at the wrist
configurations this grid uses, that is where the arm itself is.

PolyScope cannot catch it either: the controller knows a TCP point, not the
shape bolted to the flange, so its own collision checking never sees the
plate.

THE TOOL, AS TWO STACKED BOXES (tool0 frame, +Z out of the flange)
      z = 0      flange face
      z = 33.5   top of the 99.5 x 99.5 mm adapter plate
      z = 77.1   silicone contact face, 45 x 55 mm, on a 60 x 70 mm body
The 45 x 55 contact patch is ignored here: it sits inside the 60 x 70 body,
so the body bounds it.

THE ARM, AS CAPSULES
Each link is treated as a cylinder of LINK_RADIUS_M about the straight line
between two joint centres, which the UR5's rounded tubes fit inside well
enough for a clearance test.

WHERE THE RADIUS CAME FROM
Two independent numbers, 5 mm apart:
  * measured with callipers on the Wrist 2 housing: 75 mm diameter -> 37.5 mm
  * inferred from the near-miss: the tool model puts its nearest point
    44.4 mm from the Wrist 1 -> Wrist 2 axis in that pose, and the gap to the
    housing was eyeballed at 2 mm, giving 42.4 mm
The larger one is used. Being 5 mm pessimistic costs a little reach; being
5 mm optimistic costs a collision.
"""

import numpy as np

# --- tool solid ----------------------------------------------------------
# (half-x, half-y, z_from, z_to) in metres, in the tool0 frame.
TOOL_BOXES = [
    (99.5 / 2000.0, 99.5 / 2000.0, 0.0,    0.0335),   # adapter plate
    (60.0 / 2000.0, 70.0 / 2000.0, 0.0335, 0.0771),   # sensor body
]

# --- arm ------------------------------------------------------------------
LINK_RADIUS_M = 0.0425
# Which joint centres bound each link, as indices into the 7 frame origins
# returned by joint_origins(): 0 base, 1 shoulder, 2 elbow, 3 wrist1,
# 4 wrist2, 5 wrist3, 6 flange. The wrist3->flange link is left out: the
# tool is bolted to it, so it is always touching by definition.
LINK_SEGMENTS = [(1, 2), (2, 3), (3, 4), (4, 5)]

# Sampling density on each box face. 12 puts a point every ~8 mm on the
# plate, which is finer than the 20 mm clearance being tested for.
GRID_N = 12


def joint_origins(q, dh_fn):
    """The 7 frame origins along the arm for a joint vector.

    dh_fn is pose_utils._ur5_dh, passed in so this file does not re-declare
    the DH table - one copy of those numbers in the repo, not two.
    """
    T = np.eye(4)
    origins = [T[:3, 3].copy()]
    for i in range(6):
        T = T @ dh_fn(q[i], i)
        origins.append(T[:3, 3].copy())
    return T, origins


def tool_surface_points(T_flange, n=GRID_N):
    """Points covering the surface of the tool solid, in base coordinates."""
    R, p = T_flange[:3, :3], T_flange[:3, 3]
    pts = []
    for hx, hy, z0, z1 in TOOL_BOXES:
        us = np.linspace(-hx, hx, n)
        vs = np.linspace(-hy, hy, n)
        zs = np.linspace(z0, z1, max(2, int(n * (z1 - z0) / (2 * hx)) + 2))
        for u in us:                      # the two faces normal to +Z
            for v in vs:
                for z in (z0, z1):
                    pts.append(p + R @ np.array([u, v, z]))
        for u in (-hx, hx):               # the four sides
            for v in vs:
                for z in zs:
                    pts.append(p + R @ np.array([u, v, z]))
        for v in (-hy, hy):
            for u in us:
                for z in zs:
                    pts.append(p + R @ np.array([u, v, z]))
    return np.asarray(pts)


def _point_to_segment(P, A, B):
    AB = B - A
    t = np.clip((P - A) @ AB / max(AB @ AB, 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (A + np.outer(t, AB)), axis=1)


def clearance(q, dh_fn, radius_m=LINK_RADIUS_M):
    """Smallest gap in metres between the tool solid and any arm link.

    Negative means the two already overlap. Returns (gap, which_link).
    """
    T, origins = joint_origins(q, dh_fn)
    pts = tool_surface_points(T)
    worst, where = None, ""
    for a, b in LINK_SEGMENTS:
        d = _point_to_segment(pts, origins[a], origins[b]).min() - radius_m
        if worst is None or d < worst:
            worst, where = d, f"link{a}-{b}"
    return worst, where
