"""Crowd steering in 2-D (social force + time-to-collision avoidance, an RVO-lite), baked to per-frame tracks.

    from worldkit import crowdsim as CS
    agents = [dict(id="a1", pos=(0, 0), goals=[(20, 0), (20, 15)], speed=1.3),
              dict(id="a2", pos=(20, 1), goals=[(0, 0)], speed=1.1, wait=2.0, loop=True)]
    tracks = CS.simulate(agents, obstacles=[(8, -2, 12, 2), ((5, 10), 1.5)], frames=300, fps=30, seed=0)
    x, y, heading, speed = tracks["a1"][120]          # heading: radians, 0 = +X, counter-clockwise
    bank = CS.lean(tracks["a1"], fps=30)              # degrees per frame, positive = leaning into a left turn

Pure Python (no Blender, no numpy): bake once at build time, then drive instances / locomotion from the tracks.
agents.person() faces 0 = +Y: use facing(heading) to convert.

Per frame each moving agent: follows its path (a visibility graph around the obstacles, re-planned when pushed
off it), adds a short-range separation and a time-to-collision avoidance push from its neighbours (uniform grid,
`neighbour_radius`), keeps right in head-on encounters, turns at most `max_turn_deg_s`, slows down behind
whoever blocks it, accelerates / decelerates within limits, and finally overlaps are resolved by projection
(standing agents are pushed less than walkers), so agents always keep r1 + r2 apart and stay out of obstacles.
Agents before their start_frame stand still at `pos` (they still occupy their place).

Converging traffic (work crews, caravans, pilgrims) is placed along streams, not on a grid:

    units = CS.streams(goal=(0, 290), sources=[(-200, 520), (150, 290), (260, 480)], spacing=14, seed=4)
    for x, y, heading, k in units: ...                # heading toward the goal along the stream, k = stream index
"""
import heapq
import math
import random

G = 9.81
_EPS_SEP = 1e-3          # extra gap left by the overlap projection (m)


def facing(heading):
    """agents.person() facing (radians, 0 = +Y) from a crowdsim heading (0 = +X)."""
    return heading - math.pi / 2


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- obstacles

def _norm_obstacles(obstacles):
    boxes, circles = [], []
    for o in obstacles or ():
        if len(o) == 2 and isinstance(o[0], (tuple, list)):
            (cx, cy), r = o
            circles.append((float(cx), float(cy), float(r)))
        elif len(o) == 4:
            x0, y0, x1, y1 = (float(v) for v in o)
            boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        else:
            raise ValueError(f"crowdsim: obstacle {o!r}: expected (xmin, ymin, xmax, ymax) or ((cx, cy), r)")
    return boxes, circles


def _seg_hits_box(ax, ay, bx, by, x0, y0, x1, y1):
    """Liang-Barsky: does segment a-b cross the open box?"""
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if p == 0:
            if q <= 0:
                return False
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t1 - t0 > 1e-9


def _seg_hits_circle(ax, ay, bx, by, cx, cy, r):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / L2))
    px, py = ax + t * dx - cx, ay + t * dy - cy
    return px * px + py * py < r * r


class _Obstacles:
    """Obstacles inflated per agent radius, a coarse grid for local queries and a visibility-graph planner."""

    def __init__(self, obstacles, margin=0.3, cell=4.0):
        self.boxes, self.circles = _norm_obstacles(obstacles)
        self.margin, self.cell = margin, cell
        self.grid = {}
        reach = 1.5
        for k, b in enumerate(self.boxes):
            self._bin(("b", k), b[0] - reach, b[1] - reach, b[2] + reach, b[3] + reach)
        for k, c in enumerate(self.circles):
            self._bin(("c", k), c[0] - c[2] - reach, c[1] - c[2] - reach, c[0] + c[2] + reach, c[1] + c[2] + reach)
        self._graphs = {}

    def __bool__(self):
        return bool(self.boxes or self.circles)

    def _bin(self, key, x0, y0, x1, y1):
        c = self.cell
        for gx in range(math.floor(x0 / c), math.floor(x1 / c) + 1):
            for gy in range(math.floor(y0 / c), math.floor(y1 / c) + 1):
                self.grid.setdefault((gx, gy), []).append(key)

    def near(self, x, y):
        return self.grid.get((math.floor(x / self.cell), math.floor(y / self.cell)), ())

    def closest(self, key, x, y):
        """(distance from the obstacle's surface (negative inside), outward normal)."""
        kind, k = key
        if kind == "b":
            x0, y0, x1, y1 = self.boxes[k]
            if x0 < x < x1 and y0 < y < y1:                        # inside: leave by the nearest side
                d = min((x - x0, -1.0, 0.0), (x1 - x, 1.0, 0.0), (y - y0, 0.0, -1.0), (y1 - y, 0.0, 1.0))
                return -d[0], d[1], d[2]
            px, py = min(max(x, x0), x1), min(max(y, y0), y1)
            dx, dy = x - px, y - py
            d = math.hypot(dx, dy)
            return d, dx / d, dy / d
        cx, cy, r = self.circles[k]
        dx, dy = x - cx, y - cy
        d = math.hypot(dx, dy)
        if d < 1e-9:
            return -r, 1.0, 0.0
        return d - r, dx / d, dy / d

    def visible(self, ax, ay, bx, by, rad):
        e = rad + 0.02
        for x0, y0, x1, y1 in self.boxes:
            if _seg_hits_box(ax, ay, bx, by, x0 - e, y0 - e, x1 + e, y1 + e):
                return False
        for cx, cy, r in self.circles:
            if _seg_hits_circle(ax, ay, bx, by, cx, cy, r + e):
                return False
        return True

    def inside(self, x, y, rad):
        for x0, y0, x1, y1 in self.boxes:
            if x0 - rad < x < x1 + rad and y0 - rad < y < y1 + rad:
                return True
        for cx, cy, r in self.circles:
            if (x - cx) ** 2 + (y - cy) ** 2 < (r + rad) ** 2:
                return True
        return False

    def _graph(self, rad):
        key = round(rad, 2)
        if key in self._graphs:
            return self._graphs[key]
        m = rad + self.margin
        pts = []
        for x0, y0, x1, y1 in self.boxes:
            pts += [(x0 - m, y0 - m), (x1 + m, y0 - m), (x1 + m, y1 + m), (x0 - m, y1 + m)]
        for cx, cy, r in self.circles:
            R = (r + m) / math.cos(math.pi / 8)
            pts += [(cx + R * math.cos(a * math.pi / 4), cy + R * math.sin(a * math.pi / 4)) for a in range(8)]
        pts = [p for p in pts if not self.inside(p[0], p[1], rad + 0.05)]
        adj = [[] for _ in pts]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if self.visible(pts[i][0], pts[i][1], pts[j][0], pts[j][1], rad):
                    d = math.dist(pts[i], pts[j])
                    adj[i].append((j, d))
                    adj[j].append((i, d))
        self._graphs[key] = (pts, adj)
        return pts, adj

    def plan(self, ax, ay, bx, by, rad):
        """Waypoints from a to b around the obstacles (ending with b); [b] when the way is clear or blocked."""
        if not self or self.visible(ax, ay, bx, by, rad):
            return [(bx, by)]
        pts, adj = self._graph(rad)
        n = len(pts)
        S, T = n, n + 1
        dist = {S: 0.0}
        prev = {}
        heap = [(0.0, S)]
        to_goal = {i: math.dist(p, (bx, by)) for i, p in enumerate(pts) if self.visible(p[0], p[1], bx, by, rad)}
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, math.inf):
                continue
            if u == T:
                break
            if u == S:
                nbrs = [(i, math.dist((ax, ay), p)) for i, p in enumerate(pts) if self.visible(ax, ay, p[0], p[1], rad)]
            else:
                nbrs = list(adj[u])
                if u in to_goal:
                    nbrs.append((T, to_goal[u]))
            for v, w in nbrs:
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(heap, (nd, v))
        if T not in prev:
            return [(bx, by)]
        out, u = [], prev[T]
        while u != S:
            out.append(pts[u])
            u = prev[u]
        return out[::-1] + [(bx, by)]


# ---------------------------------------------------------------- simulation

def simulate(agents, obstacles=(), frames=300, fps=30, seed=0, max_turn_deg_s=120.0, neighbour_radius=3.0,
             horizon_s=2.0, accel=1.5, decel=3.0, keep_right=0.35):
    """Steer `agents` for `frames` frames; returns {id: [(x, y, heading_rad, speed_m_s), ...]} (one per frame).

    agents: dicts {id, pos: (x, y), goals: [(x, y), ...] visited in order, speed (preferred m/s), radius (0.3),
    loop (False: stop for good at the last goal), wait (s idle at each goal, 0), start_frame (0),
    heading (rad, default: toward the first goal), moving (True: already walking at the start)}.
    obstacles: boxes (xmin, ymin, xmax, ymax) or circles ((cx, cy), r).
    speed in the tracks is the forward ground speed (what the feet must match); 0 while waiting or done."""
    dt = 1.0 / fps
    max_turn = math.radians(max_turn_deg_s) * dt
    obs = _Obstacles(obstacles)
    N = len(agents)
    ids = [a.get("id", i) for i, a in enumerate(agents)]
    X = [float(a["pos"][0]) for a in agents]
    Y = [float(a["pos"][1]) for a in agents]
    R = [float(a.get("radius", 0.3)) for a in agents]
    P = [float(a.get("speed", 1.3)) for a in agents]
    goals = [[(float(g[0]), float(g[1])) for g in a.get("goals", ())] for a in agents]
    loop = [bool(a.get("loop", False)) for a in agents]
    wait = [float(a.get("wait", 0.0)) for a in agents]
    start = [int(a.get("start_frame", 0)) for a in agents]
    gi = [0] * N
    done = [not g for g in goals]
    wait_left = [0.0] * N
    H, V = [], []
    for i, a in enumerate(agents):
        if "heading" in a:
            h = float(a["heading"])
        elif goals[i]:
            h = math.atan2(goals[i][0][1] - Y[i], goals[i][0][0] - X[i])
        else:
            h = 0.0
        H.append(h)
        V.append(P[i] if (a.get("moving", True) and not done[i] and start[i] <= 0) else 0.0)
    rngs = [random.Random(f"crowdsim:{seed}:{ids[i]}") for i in range(N)]
    paths = [obs.plan(X[i], Y[i], goals[i][0][0], goals[i][0][1], R[i]) if goals[i] else [] for i in range(N)]
    _resolve(X, Y, R, [True] * N, obs, 1.0 / (2 * (max(R) if R else 0.3) + 2 * _EPS_SEP), iters=50)
    stuck = [0.0] * N
    detour = [(0.0, 0)] * N                       # (extra heading, frames left) after being stuck
    out = [[(X[i], Y[i], H[i], V[i])] for i in range(N)]
    nr, nr2 = neighbour_radius, neighbour_radius * neighbour_radius
    inv = 1.0 / nr
    maxr = max(R) if R else 0.3
    pcell = 2 * maxr + 2 * _EPS_SEP
    pinv = 1.0 / pcell
    floor = math.floor
    cos, sin, atan2, sqrt = math.cos, math.sin, math.atan2, math.sqrt

    def stop_at(i):
        return wait[i] > 0 or (gi[i] == len(goals[i]) - 1 and not loop[i])

    for f in range(1, frames):
        VX = [cos(H[i]) * V[i] for i in range(N)]
        VY = [sin(H[i]) * V[i] for i in range(N)]
        grid = {}
        for i in range(N):
            grid.setdefault((floor(X[i] * inv), floor(Y[i] * inv)), []).append(i)
        moving = [False] * N
        ox, oy = X[:], Y[:]
        for i in range(N):
            if f < start[i] or done[i]:
                V[i] = 0.0
                continue
            if wait_left[i] > 0:
                wait_left[i] -= dt
                V[i] = 0.0
                if wait_left[i] <= 0:
                    _advance(i, gi, goals, loop, done, paths, obs, X, Y, R)
                continue
            path = paths[i]
            xi, yi, ri, pi = X[i], Y[i], R[i], P[i]
            tx, ty = path[0]
            dx, dy = tx - xi, ty - yi
            d = sqrt(dx * dx + dy * dy)
            last = len(path) == 1
            tol = max(0.25, ri) if last else max(0.5, ri + 0.2)
            if d < tol:
                if not last:
                    path.pop(0)
                    tx, ty = path[0]
                    dx, dy = tx - xi, ty - yi
                    d = sqrt(dx * dx + dy * dy)
                    last = len(path) == 1
                elif stop_at(i):
                    V[i] = 0.0
                    if wait[i] > 0:
                        wait_left[i] = wait[i]
                    else:
                        _advance(i, gi, goals, loop, done, paths, obs, X, Y, R)
                    continue
                else:
                    _advance(i, gi, goals, loop, done, paths, obs, X, Y, R)
                    path = paths[i]
                    tx, ty = path[0]
                    dx, dy = tx - xi, ty - yi
                    d = sqrt(dx * dx + dy * dy)
                    last = len(path) == 1
            if obs and (f + i) % 10 == 0:                 # string pulling / re-plan when pushed off the path
                if len(path) > 1 and obs.visible(xi, yi, path[1][0], path[1][1], ri):
                    path.pop(0)
                elif not obs.visible(xi, yi, path[0][0], path[0][1], ri):
                    g = goals[i][gi[i]]
                    paths[i] = path = obs.plan(xi, yi, g[0], g[1], ri)
                tx, ty = path[0]
                dx, dy = tx - xi, ty - yi
                d = sqrt(dx * dx + dy * dy)
                last = len(path) == 1
            vdes = pi
            if last and stop_at(i):
                vdes = pi * min(1.0, d / max(0.5, pi * 0.8))
                vdes = max(vdes, min(0.2, pi))
            if d > 1e-9:
                wx, wy = dx / d * vdes, dy / d * vdes
            else:
                wx = wy = 0.0
            fx, fy = wx, wy
            nbrs = []
            cx0, cy0 = floor(xi * inv), floor(yi * inv)
            wn = sqrt(wx * wx + wy * wy)
            for gx in (cx0 - 1, cx0, cx0 + 1):
                for gy in (cy0 - 1, cy0, cy0 + 1):
                    cell = grid.get((gx, gy))
                    if not cell:
                        continue
                    for j in cell:
                        if j == i:
                            continue
                        px, py = X[j] - xi, Y[j] - yi
                        d2 = px * px + py * py
                        if d2 > nr2:
                            continue
                        dist = sqrt(d2) or 1e-6
                        rs = ri + R[j]
                        nbrs.append((j, px, py, dist, rs))
                        gap = dist - rs
                        if gap < 0.5:                                   # short-range separation
                            k = pi * (0.5 - gap) / 0.5
                            fx -= px / dist * k
                            fy -= py / dist * k
                        # time to collision with i's desired velocity against j's current one
                        ux, uy = wx - VX[j], wy - VY[j]
                        a = ux * ux + uy * uy
                        if a < 1e-9:
                            continue
                        b = px * ux + py * uy
                        if b <= 0:
                            continue                                    # moving apart
                        rr = rs + 0.1
                        c = d2 - rr * rr
                        disc = b * b - a * c
                        if disc <= 0:
                            continue
                        ttc = (b - sqrt(disc)) / a if c > 0 else 0.0
                        if ttc >= horizon_s:
                            continue
                        qx, qy = px - ux * ttc, py - uy * ttc               # j relative to i at the contact
                        qn = sqrt(qx * qx + qy * qy)
                        ax_, ay_ = (-qx / qn, -qy / qn) if qn > 1e-6 else (0.0, 0.0)
                        if wn > 1e-6 and wx * VX[j] + wy * VY[j] < 0:       # head-on: keep to the right
                            ax_ += keep_right * wy / wn
                            ay_ -= keep_right * wx / wn
                        an = sqrt(ax_ * ax_ + ay_ * ay_)
                        if an < 1e-9:
                            continue
                        k = pi * 1.5 * ((horizon_s - ttc) / horizon_s) ** 2
                        fx += ax_ / an * k
                        fy += ay_ / an * k
            if obs:
                for key in obs.near(xi, yi):
                    cl, nx_, ny_ = obs.closest(key, xi, yi)
                    clear = cl - ri
                    if clear < 0.6:
                        k = pi * (0.6 - clear) / 0.6
                        dot = fx * nx_ + fy * ny_
                        if dot < 0:                                     # slide along the wall, not into it
                            fx -= nx_ * dot
                            fy -= ny_ * dot
                        fx += nx_ * k * 0.5
                        fy += ny_ * k * 0.5
            fn = sqrt(fx * fx + fy * fy)
            hd = atan2(fy, fx) if fn > 1e-4 else H[i]
            ext, left = detour[i]
            if left > 0:
                hd += ext
                detour[i] = (ext, left - 1)
            diff = _wrap(hd - H[i])
            H[i] = _wrap(H[i] + max(-max_turn, min(max_turn, diff)))
            rem = abs(_wrap(hd - H[i]))
            target = min(fn, vdes) * max(0.0, cos(rem))
            hx, hy = cos(H[i]), sin(H[i])
            for j, px, py, dist, rs in nbrs:                            # slow down behind whoever blocks
                ahead = px * hx + py * hy
                if ahead <= 0:
                    continue
                lat = abs(px * hy - py * hx)
                if lat >= rs + 0.05:
                    continue
                gap = ahead - sqrt(max(0.0, rs * rs - lat * lat)) - 0.05
                cap = max(0.0, gap) / 0.5 + max(0.0, VX[j] * hx + VY[j] * hy)
                if cap < target:
                    target = cap
            v = V[i]
            v = min(target, v + accel * dt) if target > v else max(target, v - decel * dt)
            V[i] = v
            X[i] = xi + hx * v * dt
            Y[i] = yi + hy * v * dt
            moving[i] = True
            if v < 0.05:
                stuck[i] += dt
                if stuck[i] > 1.5 and detour[i][1] <= 0:
                    detour[i] = (rngs[i].choice((-1, 1)) * rngs[i].uniform(0.6, 1.2), int(fps * 1.0))
                    stuck[i] = 0.0
            else:
                stuck[i] = 0.0
        _resolve(X, Y, R, moving, obs, pinv)
        for i in range(N):
            if moving[i]:
                hx, hy = cos(H[i]), sin(H[i])
                fwd = min(V[i], max(0.0, ((X[i] - ox[i]) * hx + (Y[i] - oy[i]) * hy) / dt))
                V[i] = fwd                                      # blocked: what the feet really cover
                out[i].append((X[i], Y[i], H[i], fwd))
            else:
                out[i].append((X[i], Y[i], H[i], 0.0))
    return {ids[i]: out[i] for i in range(N)}


def _advance(i, gi, goals, loop, done, paths, obs, X, Y, R):
    gi[i] += 1
    if gi[i] >= len(goals[i]):
        if loop[i]:
            gi[i] = 0
        else:
            gi[i] = len(goals[i]) - 1
            done[i] = True
            return
    g = goals[i][gi[i]]
    paths[i] = obs.plan(X[i], Y[i], g[0], g[1], R[i])


def _resolve(X, Y, R, moving, obs, pinv, iters=12):
    """Push overlapping agents apart (walkers move more than standing people) and out of obstacles."""
    N = len(X)
    floor, sqrt = math.floor, math.sqrt
    mob = [1.0 if m else 0.25 for m in moving]
    for it in range(iters):
        fixed = False
        grid = {}
        for i in range(N):
            grid.setdefault((floor(X[i] * pinv), floor(Y[i] * pinv)), []).append(i)
        for (gx, gy), cell in grid.items():
            for ddx, ddy in ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1)):
                other = cell if (ddx, ddy) == (0, 0) else grid.get((gx + ddx, gy + ddy))
                if not other:
                    continue
                for a, i in enumerate(cell):
                    for j in (other[a + 1:] if other is cell else other):
                        px, py = X[j] - X[i], Y[j] - Y[i]
                        rs = R[i] + R[j] + _EPS_SEP
                        d2 = px * px + py * py
                        if d2 >= rs * rs:
                            continue
                        d = sqrt(d2)
                        if d < 1e-9:
                            ang = (i * 2.399963) % (2 * math.pi)
                            px, py, d = math.cos(ang), math.sin(ang), 1.0
                            over = rs
                        else:
                            over = rs - d
                        wi = mob[i] / (mob[i] + mob[j])
                        nx, ny = px / d, py / d
                        X[i] -= nx * over * wi
                        Y[i] -= ny * over * wi
                        X[j] += nx * over * (1 - wi)
                        Y[j] += ny * over * (1 - wi)
                        fixed = True
        if obs:
            for i in range(N):
                for key in obs.near(X[i], Y[i]):
                    cl, nx, ny = obs.closest(key, X[i], Y[i])
                    pen = R[i] + _EPS_SEP - cl
                    if pen > 0:
                        X[i] += nx * pen
                        Y[i] += ny * pen
                        fixed = True
        if not fixed:
            return


def lean(track, fps, max_deg=8.0, smooth_s=0.3):
    """Per-frame bank angle in degrees (positive = leaning into a left / counter-clockwise turn) from the turn
    rate x speed of a track (x, y, heading, speed), clamped to +-max_deg and smoothed (centred window)."""
    n = len(track)
    if n < 2:
        return [0.0] * n
    hs = [track[0][2]]
    for s in track[1:]:
        hs.append(hs[-1] + _wrap(s[2] - hs[-1]))
    raw = []
    for k in range(n):
        a, b = max(0, k - 1), min(n - 1, k + 1)
        om = (hs[b] - hs[a]) * fps / (b - a)
        ang = math.degrees(math.atan2(track[k][3] * om, G))
        raw.append(max(-max_deg, min(max_deg, ang)))
    w = max(0, int(round(smooth_s * fps / 2)))
    if not w:
        return raw
    pre = [0.0]
    for v in raw:
        pre.append(pre[-1] + v)
    return [(pre[min(n, k + w + 1)] - pre[max(0, k - w)]) / (min(n, k + w + 1) - max(0, k - w)) for k in range(n)]


# ---------------------------------------------------------------- converging streams (work traffic, caravans)
def streams(goal, sources, spacing=12.0, jitter=0.3, lateral=2.5, bend=0.25, stop=20.0, seed=0, avoid=None,
            min_gap=None, phase=True):
    """Units (sledge teams, porters, camels...) strung along curved streams from each source to `goal`, as traffic
    converging on one place reads (not a parade ground): each stream is a quadratic curve bent sideways by up to
    `bend` x its length, units every `spacing` m along it (+- `jitter` x spacing), offset sideways by up to
    `lateral` m, facing along the stream toward the goal; they stop `stop` m short of it. avoid(x, y) -> True
    skips a spot (a house, a monument); min_gap (default spacing / 2) keeps units of merging streams apart.
    Returns [(x, y, heading, stream index)], heading in radians (0 = +X, crowdsim convention)."""
    rnd = random.Random(seed)
    gx, gy = goal
    gap = spacing / 2 if min_gap is None else min_gap
    out = []
    cell = {}

    def free(x, y):
        cx, cy = int(math.floor(x / gap)), int(math.floor(y / gap))
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for (px, py) in cell.get((cx + i, cy + j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < gap * gap:
                        return False
        return True
    for k, (sx, sy) in enumerate(sources):
        dx, dy = gx - sx, gy - sy
        L = math.hypot(dx, dy)
        if L <= stop + spacing:
            continue
        nx, ny = -dy / L, dx / L
        b = rnd.uniform(-bend, bend) * L
        cx, cy = (sx + gx) / 2 + nx * b, (sy + gy) / 2 + ny * b          # the curve's control point

        def at(t):
            u = 1 - t
            return (u * u * sx + 2 * u * t * cx + t * t * gx, u * u * sy + 2 * u * t * cy + t * t * gy)
        pts = [at(i / 200) for i in range(201)]                           # arc length table
        acc = [0.0]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            acc.append(acc[-1] + math.hypot(bx - ax, by - ay))
        total = acc[-1]
        s = rnd.uniform(0, spacing) if phase else 0.0
        while s < total - stop:
            i = next((j for j in range(1, len(acc)) if acc[j] >= s), len(acc) - 1)
            (ax, ay), (bx, by) = pts[i - 1], pts[i]
            seg = max(acc[i] - acc[i - 1], 1e-9)
            w = (s - acc[i - 1]) / seg
            x, y = ax + (bx - ax) * w, ay + (by - ay) * w
            hx, hy = (bx - ax) / seg, (by - ay) / seg
            off = rnd.uniform(-lateral, lateral)
            x, y = x - hy * off, y + hx * off
            if (avoid is None or not avoid(x, y)) and free(x, y):
                out.append((x, y, math.atan2(hy, hx), k))
                cell.setdefault((int(math.floor(x / gap)), int(math.floor(y / gap))), []).append((x, y))
            s += spacing * (1 + rnd.uniform(-jitter, jitter))
    return out
