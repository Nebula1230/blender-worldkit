"""Lived-in clutter: props scattered in clusters (camps, workshops, market corners) and grouped features
(shade shelters with jars under them, heaps, rows of water jars), as instance points for worldkit.instancing.

    from worldkit import camps, instancing as inst
    K = {"jar": [0, 1], "basket": [2], ...}                 # kind -> variant indices in the prop collection
    pts = camps.clutter((x0, x1, y0, y1), 70, rnd, K, mix=camps.MIX)
    pts += camps.features(area, rnd, K, shelters=3, heaps=2, rows=1)
    pts += camps.roof((x0, x1, y0, y1), 3.55, rnd, K)    # a used flat roof: density per m2, sun shelters
    inst.instancer_cells("camp", props_collection, pts)

A point is (x, y, z, rx, ry, rz, sx, sy, sz, idx). `mix` = [(kind, weight, (scale_min, scale_max)), ...];
kinds missing from K are skipped, so one mix serves several prop libraries. `avoid(x, y)` keeps paths clear.
"""
import math

MIX = [("jar", 6, (0.9, 1.5)), ("basket", 5, (0.9, 1.4)), ("coil", 4, (0.9, 1.3)), ("lever", 4, (1.0, 1.0)),
       ("log", 3, (1.0, 1.0)), ("wedge", 2, (0.9, 1.4)), ("tool", 3, (0.9, 1.2)), ("pounder", 2, (0.8, 1.3)),
       ("bowl", 2, (0.9, 1.3)), ("mat", 1, (1.0, 1.0)), ("logpile", 1, (0.8, 1.2)), ("brush", 1, (0.8, 1.2)),
       ("quern", 2, (0.9, 1.1))]
LYING = ("lever", "log")                                     # long things lie flat: no random tilt
STATION_SCALE = (0.8, 1.05)                                  # water-station jars: near their modelled size (~0.7-0.9 m)
STATION_VARIANTS = 3                                         # ... drawn from the first variants of the row kind


def clutter(area, n, rnd, K, mix=MIX, z=0.0, avoid=None, keep=None, spread=1.6, lying=LYING):
    """n props in clusters (n // 10 centres, gaussian spread in metres) over area (x0, x1, y0, y1)."""
    mix = [m for m in mix if m[0] in K]
    pts = []
    if not mix:
        return pts
    centres = [(rnd.uniform(area[0], area[1]), rnd.uniform(area[2], area[3])) for _ in range(max(1, n // 10))]
    tries = 0
    while len(pts) < n and tries < n * 6:
        tries += 1
        cx, cy = rnd.choice(centres)
        x, y = cx + rnd.gauss(0, spread), cy + rnd.gauss(0, spread)
        if not (area[0] < x < area[1] and area[2] < y < area[3]):
            continue
        if avoid and avoid(x, y):
            continue
        if keep and not keep(x, y):
            continue
        kind, _, (s0, s1) = rnd.choices(mix, weights=[m[1] for m in mix])[0]
        s = rnd.uniform(s0, s1)
        tilt = (rnd.gauss(0, 0.04), rnd.gauss(0, 0.04)) if kind not in lying else (0.0, 0.0)
        pts.append((x, y, z, tilt[0], tilt[1], rnd.uniform(0, 6.28), s, s, s, rnd.choice(K[kind])))
    return pts


def features(area, rnd, K, z=0.0, shelters=0, heaps=0, gypsum=0, jars_station=0, avoid=None,
             shelter="shelter", under=("jar", "basket", "mould"), heap="heap", small_heap="gypsum", row="jar"):
    """Grouped features: shelters with 2-5 `under` props in their shade, heaps (flattened, sunk a little),
    smaller heaps, and rows of 4-7 big `row` props (a water station). Kind names are parameters."""
    pts = []

    def ok(x, y):
        return not (avoid and avoid(x, y))
    for _ in range(shelters):
        x, y = rnd.uniform(area[0], area[1]), rnd.uniform(area[2], area[3])
        if ok(x, y):
            pts.append((x, y, z, 0, 0, rnd.uniform(0, 6.28), 1, 1, 1, rnd.choice(K[shelter])))
            for j in range(rnd.randint(2, 5)):
                kk = rnd.choice((under[0], under[1], under[2] if under[2] in K else under[0]))
                s = rnd.uniform(0.9, 1.3)
                pts.append((x + rnd.uniform(-1.2, 1.2), y + rnd.uniform(-1.0, 1.0), z, 0, 0, rnd.uniform(0, 6.28), s, s, s,
                            rnd.choice(K[kk])))
    for kind, n, (s0, s1), flat in ((heap, heaps, (1.6, 4.5), 1.0), (small_heap, gypsum, (0.7, 1.6), 1.0)):
        for _ in range(n):
            x, y = rnd.uniform(area[0], area[1]), rnd.uniform(area[2], area[3])
            if ok(x, y):
                s = rnd.uniform(s0, s1)
                pts.append((x, y, z - 0.05 * s, 0, 0, rnd.uniform(0, 6.28), s * rnd.uniform(0.8, 1.3), s, s * flat, rnd.choice(K[kind])))
    for _ in range(jars_station):
        x, y = rnd.uniform(area[0], area[1]), rnd.uniform(area[2], area[3])
        a = rnd.uniform(0, math.pi)
        big = K[row][:STATION_VARIANTS] or K[row]           # the station's big jars: the first variants of the kind
        u = 0.0
        for j in range(rnd.randint(4, 7)):
            if ok(x, y):
                # a row set down by hand (preview: identical man-high "eggs" in a ruled line): its own jar each,
                # sizes near the jar's own (STATION_SCALE), uneven gaps, a little off the line, a gap now and then
                s = rnd.uniform(*STATION_SCALE)
                off = rnd.uniform(-0.09, 0.09)
                if rnd.random() > 0.15:
                    pts.append((x + math.cos(a) * u - math.sin(a) * off, y + math.sin(a) * u + math.cos(a) * off, z,
                                rnd.uniform(-0.03, 0.03), rnd.uniform(-0.03, 0.03), rnd.uniform(0, 6.28),
                                s, s, s * rnd.uniform(0.94, 1.06), rnd.choice(big)))
                u += 0.75 * s + rnd.uniform(0.0, 0.25)
    return pts


ROOF_MIX = [("mat", 4, (0.9, 1.2)), ("jar", 4, (0.8, 1.2)), ("basket", 4, (0.9, 1.3)), ("bowl", 2, (0.9, 1.2)),
            ("brush", 2, (0.8, 1.2)), ("mould", 2, (0.9, 1.1)), ("coil", 1, (0.9, 1.2))]
ROOF_DENSITY = 0.06        # props per m2 of flat roof: a used roof, never a bare plate (preview audit DEFG-42)


def roof(area, z, rnd, K, per_m2=ROOF_DENSITY, mix=ROOF_MIX, margin=0.6, shelter="shelter", shelter_every=60.0):
    """What lies on a flat roof people use (sleeping, drying, storage) over area (x0, x1, y0, y1) at height z:
    per_m2 props per square metre in small clusters (at least one), kept `margin` m inside the parapet, and a
    sun shelter (kind `shelter`, when K has it) per `shelter_every` m2 of roof. A long roof with nothing on it reads
    from the air as a pale outlined court (a tennis court), so the count grows with the roof's area."""
    x0, x1, y0, y1 = area[0] + margin, area[1] - margin, area[2] + margin, area[3] - margin
    if x1 <= x0 or y1 <= y0:
        return []
    a = (area[1] - area[0]) * (area[3] - area[2])
    n = max(1, int(round(a * per_m2)))
    pts = clutter((x0, x1, y0, y1), n, rnd, K, mix=mix, z=z, spread=1.2)
    if shelter in K:
        for _ in range(int(a // shelter_every)):
            if x1 - x0 > 3.5 and y1 - y0 > 3.0:
                pts.append((rnd.uniform(x0 + 1.6, x1 - 1.6), rnd.uniform(y0 + 1.4, y1 - 1.4), z, 0, 0,
                            rnd.choice((0.0, math.pi / 2)) + rnd.gauss(0, 0.05), 0.8, 0.8, 0.75, rnd.choice(K[shelter])))
    return pts
