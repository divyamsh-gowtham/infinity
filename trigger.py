#!/usr/bin/env python3
"""
Software trigger: fire an inspection when a product arrives, with no sensor.

At 30 packs/min the machine has ~2000 ms per pack and uses about 5 ms of it, so
there is no reason to wait for a hardware pulse. Watching the frames is not a
compromise here - it is strictly better in one way that matters: a sensor pulse
fires on whatever frame happens to be next, while this can watch the whole
transit and hand the inspector the SHARPEST frame it saw.

State machine, with hysteresis:

    IDLE --- presence > enter ---> TRANSIT --- presence < leave ---> FIRE
     ^                            (score every frame,                 |
     |                             keep the best one)                 |
     '----------------------------------------------------------------'

FIRE happens once per product. Re-arming needs the field to actually empty
again, so one pack cannot be inspected twice - the failure that would quietly
double every count on the shift report.

Two thresholds, not one: a single threshold chatters when a product sits right
on it, firing repeatedly on one pack.

fire_on="clear" is the default, and it fires as the pack LEAVES the gate rather
than as it arrives. Measured reason: firing on arrival had only two frames to
choose between and picked one 5% of the way to the sharpest available, and the
pack was still off-centre so its code fell outside the inspection ROI and every
grade failed on template match. Waiting for the transit costs about a second of
latency - irrelevant against a 2000 ms budget at 30 ppm, and the reject actuator
sits downstream of the camera anyway.

Frames are scored on sharpness x centring, where centring comes from the
CENTROID of the difference image, not from the presence score. Presence
saturates as soon as the pack fills the gate, so it cannot tell a centred pack
from one at the edge - measured, it left the code 31-36 px off centre, outside
the grader's search window, and every good pack failed on template match. The
centroid measures displacement directly. Only one frame is ever held, so this
costs no memory.

    trig = SoftwareTrigger()
    trig.learn_empty(frames_of_empty_belt)
    for frame in stream:
        shot = trig.feed(frame)
        if shot:
            verdict = grade(shot["frame"], golden)
"""

import pathlib
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

# Presence is measured on a downscaled grey copy. 160px wide is plenty to see a
# pack arrive and keeps the check near-free, which matters because it runs on
# every frame rather than once per pack.
WORK_W = 160

# Two frames whose centring differs by less than this count as equally centred,
# and then the sharper one wins.
CENTRING_TIE = 0.05


@dataclass
class Gate:
    """
    The region watched for an arriving product, normalised 0..1.

    Deliberately narrower than the inspection ROI and centred: the trigger
    should fire when the pack is in the middle of the field, not the instant its
    leading edge appears at the frame border.
    """
    x: float = 0.30
    y: float = 0.25
    w: float = 0.40
    h: float = 0.50

    def crop(self, img):
        h, w = img.shape[:2]
        x0, y0 = int(self.x * w), int(self.y * h)
        x1, y1 = int((self.x + self.w) * w), int((self.y + self.h) * h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            raise ValueError(f"gate degenerate at {w}x{h}")
        return img[y0:y1, x0:x1]


def _work(frame):
    """Grey, downscaled copy for the presence test."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = g.shape
    if w > WORK_W:
        g = cv2.resize(g, (WORK_W, max(1, int(h * WORK_W / w))), interpolation=cv2.INTER_AREA)
    return g


def sharpness(frame):
    """
    Variance of the Laplacian, normalised by contrast.

    Normalised so it measures blur and not brightness: an unnormalised score
    ranks a bright blurred frame above a dim sharp one, which would make
    best-frame selection pick exactly the wrong frame.
    """
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    denom = max(float(g.std()), 1.0)
    return float(cv2.Laplacian(g, cv2.CV_64F).var() / (denom * denom))


@dataclass
class SoftwareTrigger:
    gate: Gate = field(default_factory=Gate)
    enter: float = 0.055          # presence score that counts as "a pack is here"
    leave: float = 0.030          # and the lower one it must fall below to re-arm
    settle: int = 2               # frames above `enter` before a transit counts
    clear: int = 2                # frames below `leave` before re-arming
    fire_on: str = "clear"        # "clear" = on exit (best frame), "settle" = on arrival
    adapt: float = 0.02           # how fast the empty reference follows the belt

    def __post_init__(self):
        self.ref = None
        self.above = 0
        self.below = 0
        self.armed = True
        self.centring = 0.0
        self._reset_best()
        self.count = 0
        self.last_fire = 0.0
        self.score = 0.0

    # ---------------------------------------------------------------- learning
    def learn_empty(self, frames):
        """
        Learn the empty field from frames of a running, empty line.

        The median rejects a frame that caught a pack, an operator's hand, or a
        camera mid-reconnect; a mean would blend all of that into the reference
        and permanently depress every later presence score.
        """
        work = [_work(f) for f in frames]
        if len(work) < 3:
            raise ValueError("learn_empty needs at least 3 frames")
        if any(w.shape != work[0].shape for w in work):
            raise ValueError("frames differ in size")
        self.ref = np.median(np.stack(work), axis=0).astype(np.float32)
        return self.ref

    def save_reference(self, path):
        """Persist the learned empty field so the next session needs no clear belt."""
        if self.ref is None:
            return False
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), np.clip(self.ref, 0, 255).astype(np.uint8)))

    def load_reference(self, path):
        """
        Reuse a previously learned empty field.

        Learning it needs 8 seconds of clear belt, which a running line never
        offers - at 30 ppm a pack arrives every 2 s - so relearning at the start
        of every session either blocks the operator or bakes product into the
        background. Learn once, keep it, relearn only on request.
        """
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return False
        self.ref = img.astype(np.float32)
        return True

    def presence(self, frame):
        """
        How much this frame differs from the empty field inside the gate, and
        where that difference sits. Returns (score, centring) where centring is
        1.0 with the product dead centre and falls to 0.0 at the gate edge.
        """
        w = _work(frame)
        if self.ref is None or self.ref.shape != w.shape:
            self.ref = w.astype(np.float32)
            return 0.0, 0.0
        diff = self.gate.crop(cv2.absdiff(w.astype(np.float32), self.ref))
        score = float(diff.mean() / 255.0)

        # Horizontal centroid of the difference: where the product actually is.
        col = diff.sum(axis=0)
        total = float(col.sum())
        if total <= 1e-6:
            return score, 0.0
        cx = float((np.arange(col.size) * col).sum() / total)
        centring = 1.0 - abs(cx / max(col.size - 1, 1) - 0.5) * 2.0
        return score, max(0.0, centring)

    # ----------------------------------------------------------------- running
    def feed(self, frame):
        """
        Offer one frame. Returns a shot dict when a product should be inspected,
        otherwise None.

        The returned frame is the sharpest seen during this pack's transit, not
        the frame that happened to cross the threshold.
        """
        s, centring = self.presence(frame)
        self.score = s
        self.centring = centring

        if s >= self.enter:
            self.below = 0
            self.above += 1
            # Centring first, sharpness only as a tiebreak. A weighted product
            # of the two was tried and is not enough: a crisp frame with the
            # pack at the gate edge still outscored a slightly soft centred one,
            # putting the code outside the grader's search window. Position is
            # the constraint that decides whether grading can work at all;
            # sharpness only decides how well.
            sh = sharpness(self.gate.crop(frame))
            near = abs(centring - self.best_centring) <= CENTRING_TIE
            if centring > self.best_centring + CENTRING_TIE or (near and sh > self.best_sharp):
                self.best_score = round(sh * centring, 4)
                self.best = frame.copy()
                self.best_sharp, self.best_presence = sh, s
                self.best_centring = centring

            if self.fire_on == "settle" and self.armed and self.above >= self.settle:
                return self._fire(s)
            return None

        # Below `enter`. Only an unambiguous clear re-arms, and only then does
        # the reference adapt - updating it while a pack sits in the gate would
        # teach the pack into the background and stop the next one registering.
        # The pack has left the gate. If we saw a full transit, this is where a
        # "clear" trigger fires, with the best frame of the whole crossing.
        fired = None
        if (self.fire_on == "clear" and self.armed
                and self.above >= self.settle and self.best is not None):
            fired = self._fire(s)
        self.above = 0

        if s < self.leave:
            self.below += 1
            if self.below >= self.clear:
                self.armed = True
                self._reset_best()
                if self.ref is not None:
                    w = _work(frame).astype(np.float32)
                    if w.shape == self.ref.shape:
                        self.ref = (1 - self.adapt) * self.ref + self.adapt * w
        return fired

    def _fire(self, s):
        self.armed = False
        self.count += 1
        self.last_fire = time.time()
        shot = {"frame": self.best, "presence": round(self.best_presence, 4),
                "sharpness": round(self.best_sharp, 4),
                "centring": round(self.best_centring, 4),
                "score": round(self.best_score, 4),
                "index": self.count, "at": self.last_fire}
        self._reset_best()
        return shot

    def _reset_best(self):
        self.best = None
        self.best_score = -1.0
        self.best_sharp = 0.0
        self.best_presence = 0.0
        self.best_centring = -1.0

    def status(self):
        return {"armed": self.armed, "presence": round(self.score, 4),
                "centring": round(self.centring, 4),
                "enter": self.enter, "leave": self.leave,
                "count": self.count,
                "has_reference": self.ref is not None}
