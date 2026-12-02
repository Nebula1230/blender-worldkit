"""Shores of rectangular water surfaces, pure Python (no Blender): which stretches of each edge are real banks
(land beyond them, not another water surface continuing the water: a canal mouth on a harbour, a branch on a
river), and reed clumps along those banks only.

    from worldkit import shores, instancing as inst
    rects = [(x0, x1, y0, y1), ...]                       # the water surfaces' world bounds (biome.water_rects(pad=0))
    for (i, ax, ay, bx, by, nx, ny) in shores.bank_runs(rects):
        ...                                               # a wet bank strip from (ax, ay)-(bx, by) outward along (nx, ny)
    pts = shores.reeds(rects, K["reed"], seed=99)         # instance points (x, y, z, rx, ry, rz, sx, sy, sz, idx)
    per = shores.reeds_by_rect(rects, K["reed"], seed=99) # {surface index: points}: one instancer per surface
    inst.instancer("reeds", col, pts)

A point of an edge is a bank when the point `probe` m outward is not inside another water rectangle. Reeds
stand in patches (a smooth seeded noise along the edge), from `off[0]` m inside the water to `off[1]` m up the
bank, never in another surface's water and never on a stretch that is no bank (preview audit AQBC-59: reeds
floating mid-basin where a canal entered the harbour; guard: worldqa on_water). Deterministic for a seed.
"""
import math
import random


def edges(r):
    """The four edges of rectangle r = (x0, x1, y0, y1) as (ax, ay, bx, by, nx, ny), outward normals, in the order
    y0, x1, y1, x0 (counter-clockwise)."""
    x0, x1, y0, y1 = r[:4]
    return ((x0, y0, x1, y0, 0, -1), (x1, y0, x1, y1, 1, 0), (x1, y1, x0, y1, 0, 1), (x0, y1, x0, y0, -1, 0))


def inside(x, y, rects, pad=0.0, skip=None):
    """True when (x, y) lies inside any rectangle (grown by `pad`) except the one at index `skip`."""
    return any(i != skip and r[0] - pad < x < r[1] + pad and r[2] - pad < y < r[3] + pad for i, r in enumerate(rects))


def is_bank(rects, i, x, y, nx, ny, probe=1.5):
    """Is the point (x, y) of rectangle i's edge with outward normal (nx, ny) a bank (land `probe` m beyond it)?"""
    return not inside(x + nx * probe, y + ny * probe, rects, 0.0, skip=i)


def bank_runs(rects, probe=1.5, step=1.0, min_len=0.5):
    """The bank stretches of every edge: [(i, ax, ay, bx, by, nx, ny)], each edge sampled every ~step m, cut where
    another water continues the surface past it; stretches shorter than min_len are dropped."""
    out = []
    for i, r in enumerate(rects):
        for (ax, ay, bx, by, nx, ny) in edges(r):
            L = math.hypot(bx - ax, by - ay)
            n = max(1, int(math.ceil(L / step)))
            ok = [is_bank(rects, i, ax + (bx - ax) * (k + 0.5) / n, ay + (by - ay) * (k + 0.5) / n, nx, ny, probe)
                  for k in range(n)]
            k = 0
            while k < n:
                if not ok[k]:
                    k += 1
                    continue
                k0 = k
                while k < n and ok[k]:
                    k += 1
                u0, u1 = k0 / n, k / n
                if (u1 - u0) * L >= min_len:
                    out.append((i, ax + (bx - ax) * u0, ay + (by - ay) * u0, ax + (bx - ax) * u1, ay + (by - ay) * u1, nx, ny))
    return out


def _vnoise(t, key):
    """Smooth seeded 1D value noise in [0, 1] (cosine-interpolated lattice values)."""
    i = math.floor(t)
    f = t - i
    a = random.Random(hash((key, i)) & 0xFFFFFFFF).random()
    b = random.Random(hash((key, i + 1)) & 0xFFFFFFFF).random()
    w = (1 - math.cos(math.pi * f)) / 2
    return a + (b - a) * w


def reeds(rects, variants, seed=99, probe=1.5, gap=(0.5, 1.4), off=(-0.6, 2.6), z=0.1, scale=(0.7, 1.25),
          patch=40.0, min_density=0.32):
    """All the reed clumps of reeds_by_rect, in one list."""
    by = reeds_by_rect(rects, variants, seed, probe, gap, off, z, scale, patch, min_density)
    return [p for i in sorted(by) for p in by[i]]


def reeds_by_rect(rects, variants, seed=99, probe=1.5, gap=(0.5, 1.4), off=(-0.6, 2.6), z=0.1, scale=(0.7, 1.25),
                  patch=40.0, min_density=0.32):
    """Reed clumps in patches along the banks: instance points (x, y, z, 0, 0, heading, s, s, s*k, variant).
    variants: the instance indices to pick from. gap: metres between clumps at full density; patch: the noise
    wavelength along an edge (m); below min_density a stretch stays bare. Never on a stretch that is no bank
    (is_bank at the clump's foot), never inside another surface's water, never more than 0.6 m past its own
    edge into another water's margin. Returns {rect index: [points]} (each surface its own instancer)."""
    variants = list(variants)
    out = {}
    if not variants:
        return out
    rnd = random.Random(seed)
    for i, r in enumerate(rects):
        pts = out.setdefault(i, [])
        for e, (ax, ay, bx, by, nx, ny) in enumerate(edges(r)):
            L = math.hypot(bx - ax, by - ay)
            key = (seed, round(ax), round(ay), e)
            t = 0.0
            while t < L:
                dens = _vnoise(t / patch, key)
                t += rnd.uniform(*gap) / max(0.15, dens)
                if dens < min_density or t >= L:
                    continue
                u = t / L
                fx, fy = ax + (bx - ax) * u, ay + (by - ay) * u
                o = rnd.uniform(*off)
                x, y = fx + nx * o, fy + ny * o
                s_ = rnd.uniform(*scale)
                h = rnd.uniform(0, 6.28)
                k = rnd.uniform(0.8, 1.2)
                v = rnd.choice(variants)
                if not is_bank(rects, i, fx, fy, nx, ny, probe):
                    continue
                if inside(x, y, rects, 0.0, skip=i) or (o > 0.6 and inside(x, y, rects, 0.6)):
                    continue
                pts.append((x, y, z, 0, 0, h, s_, s_, s_ * k, v))
    return out
