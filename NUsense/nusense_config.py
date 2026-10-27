#!/usr/bin/env python3
"""Everything specific to the NU sense vision-based tactile sensor.

One file so that a change of tooling is a change in one place. Nothing here
is read by the ATI or XELA branches, and nothing here reads from them.

WHAT THIS SENSOR IS
A flat silicone pad with a printed grid, and a camera inside looking at that
grid from behind. Pressing it against something deforms the grid; the
measurement is the IMAGE of that deformation, not a force. So:

  * there is no force signal to stop a press with. The press is POSITION
    controlled and open loop, like the ATI sweep - nothing but the robot's
    own protective stop and the operator's hand will stop it.
  * the measurement needs a REFERENCE image of the undeformed grid for every
    touch, the same way the XELA runs take a fresh baseline per pose.

GEOMETRY, AND WHY THE PRESS DEPTH IS NOT THE ATI ONE
Flange to the silicone face: 59.6 mm (from CAD, confirmed with callipers) -
26.4 mm SHORTER than the 86 mm both existing tools use.

The ATI sweep presses 15 mm past the nominal surface. That number does not
carry over. A 0.7 mm point tip pushing 15 mm into silicone is a local
indentation; a 45 x 55 mm flat plate pushing 15 mm into a 60 mm phantom is
crushing the whole thing. Measured against the calibrated surface:

    contact height   phantom radius there   left at 5 mm / 10 mm / 15 mm
    h = 47.6 mm            14.9 mm             9.9 /  4.9 / -0.1  <- through
    h = 36.4 mm            21.8 mm            16.8 / 11.8 /  6.8     the axis

At 15 mm the plate would pass through the phantom's axis at the upper point.
The contact patch tells the same story - estimated diameter sqrt(2*R*d):

    at h = 47.6 mm:  3 mm -> 19 mm,  5 mm -> 24 mm,  10 mm -> 35 mm
    at h = 36.4 mm:  3 mm -> 23 mm,  5 mm -> 30 mm,  10 mm -> 42 mm

The pad is 45 mm across, so past about 5 mm the whole pad is loaded and the
touch stops being a local measurement at all. Hence the 3 mm default.
MAX_PRESS_DEPTH_MM stays at the 12 mm the gel is rated for, as a ceiling, not
as a target.
"""

import os

import numpy as np

# --- the pad -------------------------------------------------------------
# PAD_LONG lies along the CIRCUMFERENCE, PAD_SHORT down the strip. That is
# the safer of the two orientations: the pad edge hangs below the contact
# point by half its slant-direction size, so putting the SHORT edge down the
# slant keeps the lowest corner 10.8 mm above the holder rim instead of
# 6.9 mm. It also matches the XELA convention (long edge circumferential).
PAD_LONG_MM = 55.0          # along the circumference -> tool +Y
PAD_SHORT_MM = 45.0         # down the strip          -> tool +X

# Flange to silicone face, along tool +Z. The single most important number
# here: every contact point is computed as TCP + R @ TOOL_TIP_OFFSET.
#
# 77.1 = 33.5 (flange to the top of the adapter plate) + 43.6 (plate to the
# silicone face). An earlier version used 59.6, which was the plate-to-
# silicone distance alone - it left out the plate entirely. Because this
# press is open loop, that 17.5 mm went straight into the indentation: a
# commanded 3 mm press would have driven 20.5 mm into the phantom, past the
# 12 mm the gel is rated for. It also put the start pose 17.5 mm lower than
# intended, which is why run_nusense_touch refused to start after
# execution/start_pose.py.
TOOL_TIP_OFFSET = np.array([0.0, 0.0, 0.0771])

# --- self-collision ------------------------------------------------------
# The adapter plate reaches 70 mm from the tool axis and the arm is not
# always out of its way. See collision.py.
MIN_LINK_CLEARANCE_MM = 20.0

# --- the press -----------------------------------------------------------
PRESS_DEPTH_MM = 2.0        # past the calibrated surface - see the docstring
                            #
                            # Down from 3 for two reasons. The top point now
                            # sits at h=0.95 where the phantom radius is only
                            # 8.6 mm, and 3 mm there is 35% of it - over the
                            # MAX_DEPTH_FRACTION_OF_RADIUS guard. And a real
                            # run hit a protective stop from press force, so
                            # the conservative direction is the right one
                            # until the images show how much deformation is
                            # actually needed to read the grid.
MAX_PRESS_DEPTH_MM = 12.0   # absolute ceiling (gel travel), never a target
# Refuse a depth that would eat more than this fraction of the phantom's
# local radius. At the upper point the radius is only 14.9 mm, so 0.35 caps
# that pose near 5 mm however large PRESS_DEPTH_MM is set.
MAX_DEPTH_FRACTION_OF_RADIUS = 0.35

APPROACH_STANDOFF_MM = 8.0   # hover this far off the surface before pressing
                             #
                             # Down from 15. The press is open loop, so every
                             # millimetre of approach travel is a millimetre
                             # that turns into indentation if the phantom is
                             # bigger than the model. 8 mm still clears the
                             # surface on this phantom, which is the one the
                             # ICP calibration was recorded from.

# --- tool tilt -----------------------------------------------------------
# The ATI and XELA generators tilt the tool 7 deg (high) to 14 deg (low)
# toward vertical, to keep the holder clear of the phantom. For a FLAT pad
# that tilt is actively harmful: it drops the leading edge below the centre
# by (half the pad) * sin(tilt), which on a 45 mm pad is 3.9 mm at 10 deg and
# 5.4 mm at 14 deg. Pressing 3 mm with that tilt loads ONLY the edge - the
# middle of the grid, which is what the camera resolves best, never touches.
#
# 0 lays the pad on the local tangent plane, so contact is central and
# symmetric. It costs holder clearance, measured at the full press depth:
#     7-14 deg  9.1 mm clear, edge-only contact
#      5 deg    7.2 mm clear, centre contacts
#      0 deg    6.4 mm clear, pad flat on the surface   <- chosen
# 6.4 mm still clears the 5 mm margin. Raise this to 5 if a particular
# phantom or holder needs the extra room.
TILT_DEG = 0.0

# --- the grid ------------------------------------------------------------
N_STRIPS = 3                # vertical strips, evenly spaced over ARC_DEG
                            #
                            # 3, not 5. Five strips cannot be run: at every
                            # azimuth offset tried, at least one of them puts
                            # the adapter plate inside the arm, and the only
                            # offset that clears (54 deg) is a 1-degree spike
                            # - 53 and 55 both collapse to 10 mm, so it is an
                            # IK branch artefact, not geometry.
                            #
                            # Three is not a loss of coverage. The pad spans
                            # 55 mm around the circumference while three
                            # strips sit 45 mm apart at the widest contact
                            # ring, so the circumference is still covered
                            # end to end (18% overlap low down, 57% high up).
                            # What five strips bought was repeat measurements
                            # of the same silicone, not new surface.

# Rotate the whole ring of strips by this much. With three strips the arm
# clears itself over a continuous 35-70 deg band (22.6 to 32.5 mm); 52 sits
# in the middle of it, 17 deg from either edge. At 0 deg the grid collides.
STRIP_OFFSET_DEG = 52.0
N_POINTS = 3                # per strip, evenly spaced between the two
                            # height fractions below. Three rather than two
                            # because three strips x two points was only six
                            # touches. They overlap heavily (~90%) - the pad
                            # spans 45 mm down the strip and the strip is
                            # 7.8 mm long - so these are repeat measurements
                            # of nearly the same silicone, not new surface.
                            # That is the trade accepted to keep the holder
                            # clearance below.

# All the way round: the whole phantom gets measured. The wrist does not
# wind up over a full turn because flip_wrist uses the pad's own 180 deg
# symmetry to pick the flip that keeps J6 nearest neutral - the same trick
# make_xela_strip_poses.py uses, and it lands in the same place:
#     XELA strips  J6 -69.4..81.8   net +69 deg  (0.19 turns)
#     NU sense     J6 -79.9..87.0   net +89 deg  (0.25 turns)
# --arc 180 sweeps half the phantom instead, if a cable ever needs it.
ARC_DEG = 360.0

TOP_HEIGHT_FRACTION = 0.95  # upper point, pushed up from 0.90 to lengthen
                            # the strip. NOT 1.0: at the apex every strip
                            # converges on the same patch.
MIN_HEIGHT_FRACTION = 0.80  # lower point - set by the HOLDER, not by the
                            # phantom, and raised from 0.65 after a real
                            # collision at that height.
                            #
                            # What happened: the pad pressed into the egg,
                            # the egg compressed, and as it sank the holder
                            # rim came up to meet the pad edge. The geometry
                            # check had passed at 6.5 mm of rim clearance -
                            # computed against the UNDEFORMED surface, which
                            # is not where the pad ends up once the silicone
                            # gives. 0.80 leaves 16 mm, enough to absorb that
                            # compression.

# --- holder clearance ----------------------------------------------------
HOLDER_RIM_MM = 8.0         # measured: holder rim above the base of the egg
EDGE_MARGIN_MM = 15.0       # lowest pad corner must clear the rim by this.
                            # Was 5, which passed a grid that then collided:
                            # the margin has to cover how far the egg sinks
                            # under the pad, not just the rigid geometry.

# --- motion --------------------------------------------------------------
# ~180 g with a cable, so the XELA speeds rather than the ATI ones.
A_REAL = 0.2                # rad/s^2, joint moves
V_REAL = 0.1                # rad/s
TRANSIT_LIFT_M = 0.05       # lift before moving between points on a strip
STRIP_CHANGE_LIFT_M = 0.11  # lift before swinging to the next strip
# Half a turn either way. The grid this generator produces peaks at 87 deg,
# so 180 leaves a factor of two of headroom while still refusing anything
# that would put a genuine half-turn of twist into the camera cable. The
# previous 300 was arbitrary and would have passed grids that wind up badly.
MAX_J6_DEG = 180.0

SETTLE_S = 3.0              # before the reference image, so the gel has
                            # recovered from the previous press
DWELL_S = 1.0               # held at depth while the measurement frame is taken

# --- camera --------------------------------------------------------------
CAMERA = "auto"             # which camera to open. See resolve_device().
                            #
                            # "auto" takes the first /dev/v4l/by-id capture
                            # node, which follows the device rather than the
                            # enumeration order - the same camera is video0
                            # one boot and video20 the next, so the number
                            # is not a name. Give a substring of the by-id
                            # name to pin one camera when several are
                            # attached, or a bare number to force one.
CAMERA_INDEX = CAMERA       # old name, kept so nothing else breaks
CLIP_FPS = 30.0             # used for the .mp4 container; actual grab rate
                            # is whatever the camera gives and is recorded
                            # per frame in frames.csv
# Stills are PNG (lossless) because they ARE the measurement - JPEG/mp4
# compression smears exactly the grid edges the analysis will track. The clip
# is mp4 because it is context, not data.
STILL_EXT = ".png"

# --- paths ---------------------------------------------------------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
DATA_DIR = os.path.join(THIS_DIR, "data")
POSES_CSV = os.path.join(REPO_ROOT, "data", "nusense_poses.csv")
FIGURE_PNG = os.path.join(REPO_ROOT, "figures", "nusense_poses.png")
