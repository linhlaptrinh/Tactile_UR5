#!/usr/bin/env python3
"""Camera capture for the NU sense pad: a clip per touch, stills at the marks.

WHY BOTH A CLIP AND STILLS
The clip is context - it shows the gel loading and relaxing, and it is what
you look at when a touch behaves oddly. The stills are the MEASUREMENT: one
of the undeformed grid at the hover pose, one at full press depth. Anything
computed later (grid displacement, depth map) comes from that pair, so they
are written as lossless PNG. The clip is mp4, because compression smearing
the grid edges does not matter for something you only watch.

This mirrors how the other two branches work: XELA takes a fresh baseline at
every pose before pressing, and compares against it. The reference still IS
that baseline - taken per touch, not once per run, because the gel is
viscoelastic and has not fully recovered from the previous press.

SYNCHRONISATION, WITHOUT ANY HARDWARE TRIGGER
Every frame and every still is recorded in frames.csv with its UNIX
timestamp. The robot trajectory CSV written by the runner carries the same
clock in its `t` column, alongside pose, strip, point and phase. Joining the
two on time is all the synchronisation this needs - there is no trigger
wire, and none is required, because nothing moves during a mark.

NO CAMERA, NO PROBLEM
If OpenCV is missing or no camera opens, this degrades to a recorder that
logs what it WOULD have captured and lets the run proceed. That is
deliberate: the motion half of the pipeline has to be testable before the
sensor is plugged in. Every such run is loudly flagged, and summary rows
carry empty image paths rather than silently pointing at nothing.
"""

import csv
import os
import threading
import time

try:
    import cv2
except ImportError:          # checked once, reported once
    cv2 = None

import glob
import re


def resolve_device(spec, probe_max=12):
    """Turn a camera spec into (index, description) - or (None, why not).

    WHY THIS EXISTS
    /dev/videoN is not a stable name. The number is handed out in the order
    devices enumerate, so the same camera is video0 on one boot and video20
    on the next, depending on what else is plugged in and when. Hard-coding
    a number means the run either grabs nothing or, worse, grabs a different
    camera.

    udev does publish a stable name: /dev/v4l/by-id/usb-<vendor>_<model>_
    <serial>-video-index0 is a symlink that follows the device, not the
    enumeration order. That is what this prefers.

    `spec` may be:
        "auto"          the first by-id capture node, else probe the numbers
        20 or "20"      that index, used as is
        "/dev/video20"  that path
        "NUsense"       any substring of a by-id name - the stable way to
                        pin one camera when several are attached
    """
    BY_ID = "/dev/v4l/by-id"

    def node_index(path):
        m = re.search(r"/dev/video(\d+)$", os.path.realpath(path))
        return int(m.group(1)) if m else None

    # A camera usually publishes more than one node: index0 is the one that
    # streams frames, the others carry metadata and return nothing.
    def capture_links():
        return sorted(glob.glob(os.path.join(BY_ID, "*-video-index0"))) or \
               sorted(glob.glob(os.path.join(BY_ID, "*")))

    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        return int(spec), f"/dev/video{int(spec)} (chosen by number)"

    if isinstance(spec, str) and spec.startswith("/dev/"):
        i = node_index(spec)
        if i is None:
            return None, f"{spec} is not a video device"
        return i, f"{spec} -> /dev/video{i}"

    if isinstance(spec, str) and spec != "auto":
        hits = [l for l in capture_links() if spec.lower() in os.path.basename(l).lower()]
        if not hits:
            have = [os.path.basename(l) for l in capture_links()]
            return None, (f"no camera matching {spec!r}. Present: "
                          + (", ".join(have) if have else "none"))
        i = node_index(hits[0])
        return i, f"{os.path.basename(hits[0])} -> /dev/video{i}"

    # auto
    links = capture_links()
    if links:
        i = node_index(links[0])
        if i is not None:
            return i, f"{os.path.basename(links[0])} -> /dev/video{i}"
    if cv2 is None:
        return None, "no /dev/v4l/by-id entry and OpenCV is not installed"
    for i in range(probe_max):
        if not os.path.exists(f"/dev/video{i}"):
            continue
        cap = cv2.VideoCapture(i)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return i, f"/dev/video{i} (found by probing)"
    return None, "no camera returned a frame on /dev/video0..%d" % (probe_max - 1)


class NuSenseCamera:
    """Background grabber: one thread owns the camera, callers only ask."""

    def __init__(self, out_dir, index=0, fps=30.0, still_ext=".png"):
        self.out_dir = out_dir
        self.index = index
        self.fps = fps
        self.still_ext = still_ext
        self.available = False
        self.resolved_index = None
        self.width = self.height = 0
        self.reported_fps = 0.0
        self.error = None

        self._cap = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._latest = None          # (t, frame)
        self._writer = None
        self._clip_path = None
        self._n_clip_frames = 0
        self._index_rows = []        # rows for frames.csv

        self.clips_dir = os.path.join(out_dir, "clips")
        self.stills_dir = os.path.join(out_dir, "stills")

    # --- lifecycle --------------------------------------------------------

    def open(self):
        """Open the camera. Returns True if frames are actually coming."""
        os.makedirs(self.clips_dir, exist_ok=True)
        os.makedirs(self.stills_dir, exist_ok=True)
        if cv2 is None:
            self.error = "opencv-python is not installed (pip install opencv-python)"
            print(f"  [camera] {self.error}")
            return False
        index, how = resolve_device(self.index)
        if index is None:
            self.error = how
            print(f"  [camera] {self.error}")
            return False
        print(f"  [camera] {how}")
        self.resolved_index = index
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            self.error = f"could not open /dev/video{index}"
            print(f"  [camera] {self.error}")
            cap.release()
            return False
        ok, frame = cap.read()
        if not ok or frame is None:
            self.error = (f"/dev/video{index} opened but returned no frame - "
                          "on a multi-node camera this is the metadata node")
            print(f"  [camera] {self.error}")
            cap.release()
            return False

        self._cap = cap
        self.height, self.width = frame.shape[:2]
        # Whatever the camera reports; 0 on many UVC devices, which is why
        # the clip container uses a fixed fps and frames.csv carries the real
        # per-frame timestamps.
        self.reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.available = True
        self._latest = (time.time(), frame)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"  [camera] {self.width}x{self.height}, reported fps "
              f"{self.reported_fps:.0f}, writing clips at {self.fps:.0f} fps")
        return True

    def _run(self):
        """Grab continuously; write to the clip whenever one is open."""
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            t = time.time()
            with self._lock:
                self._latest = (t, frame)
                if self._writer is not None:
                    self._writer.write(frame)
                    self._index_rows.append(
                        [f"{t:.6f}", "clip", self._n_clip_frames,
                         os.path.relpath(self._clip_path, self.out_dir)])
                    self._n_clip_frames += 1

    def close(self):
        self.stop_clip()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
        self.available = False

    # --- per-touch API ----------------------------------------------------

    def start_clip(self, tag):
        """Begin a clip for one touch. Returns its path, or '' if no camera."""
        if not self.available:
            return ""
        path = os.path.join(self.clips_dir, f"{tag}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, self.fps,
                                 (self.width, self.height))
        if not writer.isOpened():
            print(f"  [camera] could not open a writer for {path}")
            return ""
        with self._lock:
            self._writer = writer
            self._clip_path = path
            self._n_clip_frames = 0
        return path

    def stop_clip(self):
        with self._lock:
            writer, self._writer = self._writer, None
            path, self._clip_path = self._clip_path, None
            n, self._n_clip_frames = self._n_clip_frames, 0
        if writer is not None:
            writer.release()
            if n == 0 and path and os.path.exists(path):
                # An empty container is worse than no file: it looks like
                # data until something tries to read it.
                os.remove(path)
                return ""
        return path or ""

    def mark(self, label, meta=""):
        """Save the current frame as a lossless still. This is the measurement.

        The robot is stationary at every mark (settled at the hover, or held
        at depth), so taking the most recent grabbed frame is exact enough -
        no need to block waiting for a fresh one.
        """
        if not self.available:
            self._index_rows.append([f"{time.time():.6f}", f"mark:{label}",
                                     "", ""])
            return ""
        with self._lock:
            got = self._latest
        if got is None:
            return ""
        t, frame = got
        path = os.path.join(self.stills_dir, f"{label}{self.still_ext}")
        cv2.imwrite(path, frame)
        self._index_rows.append([f"{t:.6f}", f"mark:{label}", meta,
                                 os.path.relpath(path, self.out_dir)])
        return path

    # --- index ------------------------------------------------------------

    def save_index(self, path):
        """frames.csv - the join key between images and robot poses."""
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "kind", "meta", "path"])
            w.writerows(self._index_rows)
        print(f"saved {len(self._index_rows)} frame records -> {path}")
