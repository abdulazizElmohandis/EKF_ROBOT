"""
Reference paths and a pure-pursuit tracker for repeatable test trajectories.

All paths start at the map origin heading +x (East), which is where the robot
is spawned. Paths are returned as dense (N, 2) arrays of [x, y] in the map
frame; turns are geometric arcs, so the robot never has to stop and pivot.

The tracker is closed-loop on GROUND TRUTH (not on any estimate), so the
driven path is independent of sensor noise and of the estimator under test.
"""
import math

import numpy as np

from mct653_sim.noise_models import wrap_angle


# --------------------------------------------------------------------------- #
#  Path primitives
# --------------------------------------------------------------------------- #
def _line(p0, p1, ds):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(int(math.ceil(np.linalg.norm(p1 - p0) / ds)), 1)
    t = np.linspace(0.0, 1.0, n + 1)[1:, None]
    return p0 + t * (p1 - p0)


def _arc(center, radius, a0, a1, ds):
    """Arc from angle a0 to a1 (radians, sign gives direction), excluding start."""
    n = max(int(math.ceil(abs(a1 - a0) * radius / ds)), 1)
    a = np.linspace(a0, a1, n + 1)[1:]
    return np.column_stack((center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)))


def lawnmower(row_length, row_spacing, num_rows, ds=0.05):
    """Boustrophedon field-coverage pattern with semicircular headland turns.

    Rows run along x (East) and are stacked towards +y (North).
    """
    if num_rows < 1 or row_length <= 0 or row_spacing <= 0:
        raise ValueError("lawnmower needs num_rows >= 1, row_length > 0, row_spacing > 0")
    r = row_spacing / 2.0
    pts = [np.zeros((1, 2))]
    y = 0.0
    for i in range(num_rows):
        east = (i % 2 == 0)
        x0, x1 = (0.0, row_length) if east else (row_length, 0.0)
        pts.append(_line((x0, y), (x1, y), ds))
        if i < num_rows - 1:
            c = (x1, y + r)
            if east:   # turn left (CCW) from heading East to heading West
                pts.append(_arc(c, r, -math.pi / 2, math.pi / 2, ds))
            else:      # turn right (CW) from heading West to heading East
                pts.append(_arc(c, r, -math.pi / 2, -3 * math.pi / 2, ds))
            y += row_spacing
    return np.vstack(pts)


def rounded_square(side, corner_radius, laps=1, ds=0.05):
    """Counter-clockwise square with rounded corners, starting at the origin heading East."""
    r = corner_radius
    if side <= 2 * r or r <= 0:
        raise ValueError("square needs side > 2 * corner_radius > 0")
    straight = side - 2 * r
    pts = [np.zeros((1, 2))]
    for _ in range(int(laps)):
        x, y, heading = pts[-1][-1][0], pts[-1][-1][1], 0.0
        for k in range(4):
            heading = k * math.pi / 2
            end = (x + straight * math.cos(heading), y + straight * math.sin(heading))
            pts.append(_line((x, y), end, ds))
            # left turn of 90 deg: centre is r to the left of the heading
            c = (end[0] - r * math.sin(heading), end[1] + r * math.cos(heading))
            a0 = heading - math.pi / 2
            pts.append(_arc(c, r, a0, a0 + math.pi / 2, ds))
            x, y = pts[-1][-1]
    return np.vstack(pts)


def figure_eight(radius, laps=1, ds=0.05):
    """Two tangent circles through the origin: CCW loop north, then CW loop south."""
    if radius <= 0:
        raise ValueError("figure8 needs radius > 0")
    pts = [np.zeros((1, 2))]
    for _ in range(int(laps)):
        pts.append(_arc((0.0, radius), radius, -math.pi / 2, 3 * math.pi / 2, ds))
        pts.append(_arc((0.0, -radius), radius, math.pi / 2, -3 * math.pi / 2, ds))
    return np.vstack(pts)


def waypoints(points, ds=0.05):
    """Polyline through explicit [x, y] waypoints (prepends the origin if missing)."""
    pts = [np.asarray(p, float) for p in points]
    if not pts or np.linalg.norm(pts[0]) > 1e-9:
        pts.insert(0, np.zeros(2))
    out = [pts[0][None, :]]
    for a, b in zip(pts, pts[1:]):
        out.append(_line(a, b, ds))
    return np.vstack(out)


def build_path(cfg, ds=0.05):
    """Build a path from a trajectory config dict (see config/trajectories/*.yaml)."""
    kind = cfg["type"]
    if kind == "lawnmower":
        c = cfg["lawnmower"]
        return lawnmower(c["row_length"], c["row_spacing"], c["num_rows"], ds)
    if kind == "square":
        c = cfg["square"]
        return rounded_square(c["side"], c["corner_radius"], c.get("laps", 1), ds)
    if kind == "figure8":
        c = cfg["figure8"]
        return figure_eight(c["radius"], c.get("laps", 1), ds)
    if kind == "waypoints":
        return waypoints(cfg["waypoints"]["points"], ds)
    raise ValueError("unknown trajectory type '%s'" % kind)


def path_length(path):
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


# --------------------------------------------------------------------------- #
#  Pure pursuit
# --------------------------------------------------------------------------- #
class PurePursuit(object):
    """Pure-pursuit path tracker with monotonic progress along the path.

    Progress is searched only forward within a bounded window, so
    self-intersecting paths (figure-8) are tracked in the intended order.
    """

    def __init__(self, path, speed, lookahead, max_angular_speed, goal_tolerance,
                 min_speed_ratio=0.3):
        self.path = np.asarray(path, float)
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.s = np.concatenate(([0.0], np.cumsum(seg)))
        self.length = float(self.s[-1])
        self.speed = float(speed)
        self.lookahead = float(lookahead)
        self.max_w = float(max_angular_speed)
        self.goal_tol = float(goal_tolerance)
        self.min_ratio = float(min_speed_ratio)
        self.idx = 0

    def _advance_progress(self, x, y):
        s_lim = self.s[self.idx] + 2.0 * self.lookahead
        hi = int(np.searchsorted(self.s, s_lim, side="right"))
        hi = min(max(hi, self.idx + 1), len(self.path))
        d = np.hypot(self.path[self.idx:hi, 0] - x, self.path[self.idx:hi, 1] - y)
        self.idx += int(np.argmin(d))

    def compute(self, x, y, yaw):
        """Return (v, w, done) for the current ground-truth pose."""
        self._advance_progress(x, y)
        goal = self.path[-1]
        dist_goal = math.hypot(goal[0] - x, goal[1] - y)
        remaining = self.length - self.s[self.idx]
        if remaining < self.lookahead and dist_goal < self.goal_tol:
            return 0.0, 0.0, True

        j = int(np.searchsorted(self.s, self.s[self.idx] + self.lookahead))
        tx, ty = self.path[min(j, len(self.path) - 1)]
        alpha = wrap_angle(math.atan2(ty - y, tx - x) - yaw)
        ld = max(math.hypot(tx - x, ty - y), 1e-3)

        if abs(alpha) > math.pi / 2:          # target behind: rotate towards it
            return 0.0, math.copysign(self.max_w, alpha), False

        v = self.speed * max(math.cos(alpha), self.min_ratio)
        if remaining < self.lookahead:        # slow down on the final approach
            v = min(v, max(self.speed * dist_goal / self.lookahead, 0.05))
        kappa = 2.0 * math.sin(alpha) / ld
        w = v * kappa
        if abs(w) > self.max_w:               # respect the turn-rate limit, keep curvature
            w = math.copysign(self.max_w, w)
            v = abs(w / kappa) if abs(kappa) > 1e-9 else v
        return v, w, False
