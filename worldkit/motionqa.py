"""Measured motion quality: foot contacts, foot skate, ground penetration, crowd overlaps and twins.

    from worldkit import motionqa as QA
    st = QA.clip_stats(left_xyz, right_xyz, fps=30)               # per-frame foot points (m), world space
    rep = QA.report(clips={"walk_a": st}, overlaps=QA.overlaps(tracks), twins=QA.twins(assign, positions))
    for msg in QA.check(rep):                                     # DEFAULT_LIMITS, or limits={...}
        print("QA FAIL", msg)

Pure Python core (no Blender, no numpy). sample_feet() is the only Blender helper: it samples foot bones of
rigs in a scene (import bpy inside), giving the per-frame points the core measures.
Skate is the mean horizontal speed of a foot while it is near the ground (whatever its speed, weighted by height), so a foot that
slides along the ground counts; contacts (contact ratios) need both low height and low speed.
"""
import math

DEFAULT_LIMITS = {"skate_cm_s": 3.0, "penetration_cm": 2.0, "overlaps": 0, "twins": 0}

# foot bone names per rig family: CMU / generic, MPFB (game engine and default), Mixamo
FOOT_BONES = (("LeftFoot", "RightFoot"), ("foot.L", "foot.R"), ("foot_l", "foot_r"),
              ("mixamorig:LeftFoot", "mixamorig:RightFoot"), ("mixamorig_LeftFoot", "mixamorig_RightFoot"))


def _heights(foot_pos, ground, sole_cm):
    g = ground or (lambda x, y: 0.0)
    s = sole_cm / 100.0
    return [p[2] - s - g(p[0], p[1]) for p in foot_pos]


def _speeds(foot_pos, fps, horizontal=False):
    n = len(foot_pos)
    out = []
    for k in range(n):
        a, b = max(0, k - 1), min(n - 1, k + 1)
        if a == b:
            out.append(0.0)
            continue
        pa, pb = foot_pos[a], foot_pos[b]
        dz = 0.0 if horizontal else pb[2] - pa[2]
        out.append(math.sqrt((pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2 + dz * dz) * fps / (b - a))
    return out


def foot_contacts(foot_pos, fps, vel_cm_s=15.0, height_cm=6.0, ground=None, sole_cm=0.0):
    """Per-frame contact flags for one foot: speed under vel_cm_s and height above ground(x, y) (default 0)
    under height_cm. foot_pos: [(x, y, z) m] per frame; sole_cm: height of the sampled point above the sole."""
    hs = _heights(foot_pos, ground, sole_cm)
    vs = _speeds(foot_pos, fps)
    return [h * 100.0 < height_cm and v * 100.0 < vel_cm_s for h, v in zip(hs, vs)]


def _runs(flags, trim):
    """[start, end) of each run of True, minus `trim` frames at an end that is a landing or a take-off (not at
    the clip's first / last frame); runs left empty are dropped."""
    out, n, k = [], len(flags), 0
    while k < n:
        if not flags[k]:
            k += 1
            continue
        j = k
        while j < n and flags[j]:
            j += 1
        a = k if k == 0 else k + trim
        b = j if j == n else j - trim
        if b > a:
            out.append((a, b))
        k = j
    return out


def clip_stats(left_foot, right_foot, fps, ground=None, height_cm=6.0, vel_cm_s=15.0, sole_cm=0.0, trim_s=0.07):
    """{skate_cm_s, penetration_cm, contact_ratio_l, contact_ratio_r, skate_max_cm_s} for one clip.
    skate: mean horizontal speed of the feet over the frames they are within height_cm of the ground, each
    frame weighted by 2 - 2^(h / height_cm) (1 on the ground, 0 at height_cm), without the first / last trim_s of
    each stance (landing, take-off), worst foot; penetration: deepest point below the ground."""
    out = {}
    skate, skmax, pen = 0.0, 0.0, 0.0
    for side, foot in (("l", left_foot), ("r", right_foot)):
        n = len(foot)
        if not n:
            out[f"contact_ratio_{side}"] = 0.0
            continue
        hs = _heights(foot, ground, sole_cm)
        hv = _speeds(foot, fps, horizontal=True)
        H = height_cm / 100.0
        low = []
        for a, b in _runs([h < H for h in hs], max(1, int(round(trim_s * fps)))):
            # weight 1 on the ground, 0 at height_cm; the landing / take-off frames are trimmed off the run
            low += [(min(1.0, 2.0 - 2.0 ** (max(hs[k], 0.0) / H)), hv[k]) for k in range(a, b)]
        if low:
            skate = max(skate, 100.0 * sum(w * v for w, v in low) / max(1e-9, sum(w for w, _ in low)))
            skmax = max(skmax, 100.0 * max(w * v for w, v in low))
        pen = max(pen, -100.0 * min(hs))
        c = foot_contacts(foot, fps, vel_cm_s, height_cm, ground, sole_cm)
        out[f"contact_ratio_{side}"] = sum(c) / n
    out.update(skate_cm_s=skate, skate_max_cm_s=skmax, penetration_cm=max(0.0, pen))
    return out


def overlaps(tracks, radius=0.3, tol=1e-6):
    """Agent pairs closer than r1 + r2 (minus tol) in any frame. tracks: {id: [(x, y, ...), ...]} (crowdsim
    output); radius: one value or {id: r}. Uniform grid per frame."""
    ids = list(tracks)
    if len(ids) < 2:
        return 0
    rad = [radius.get(i, 0.3) if isinstance(radius, dict) else float(radius) for i in ids]
    cell = 2 * max(rad) + 1e-9
    inv = 1.0 / cell
    T = max(len(tracks[i]) for i in ids)
    bad = set()
    floor = math.floor
    for f in range(T):
        pts = []
        grid = {}
        for k, i in enumerate(ids):
            tr = tracks[i]
            if f >= len(tr):
                pts.append(None)
                continue
            x, y = tr[f][0], tr[f][1]
            pts.append((x, y))
            grid.setdefault((floor(x * inv), floor(y * inv)), []).append(k)
        for (gx, gy), cell_ks in grid.items():
            for ddx, ddy in ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1)):
                other = cell_ks if (ddx, ddy) == (0, 0) else grid.get((gx + ddx, gy + ddy))
                if not other:
                    continue
                for a, i in enumerate(cell_ks):
                    for j in (other[a + 1:] if other is cell_ks else other):
                        rs = rad[i] + rad[j] - tol
                        dx, dy = pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]
                        if dx * dx + dy * dy < rs * rs:
                            bad.add((min(i, j), max(i, j)))
    return len(bad)


def twins(assignments, positions, radius=3.0, phase_tol=0.05):
    """Pairs of agents within `radius` playing the same clip at phases closer than phase_tol (cyclic).
    assignments: {id: (clip, phase 0..1)} (motionbank.assign); positions: {id: (x, y)}."""
    ids = [i for i in assignments if i in positions]
    inv = 1.0 / radius
    grid = {}
    for i in ids:
        x, y = positions[i][0], positions[i][1]
        grid.setdefault((math.floor(x * inv), math.floor(y * inv)), []).append(i)
    n = 0
    r2 = radius * radius
    seen = set()
    for i in ids:
        x, y = positions[i][0], positions[i][1]
        ci, pi = assignments[i]
        gx, gy = math.floor(x * inv), math.floor(y * inv)
        for ax in (gx - 1, gx, gx + 1):
            for ay in (gy - 1, gy, gy + 1):
                for j in grid.get((ax, ay), ()):
                    if j == i or (j, i) in seen:
                        continue
                    cj, pj = assignments[j]
                    if cj != ci:
                        continue
                    if (positions[j][0] - x) ** 2 + (positions[j][1] - y) ** 2 > r2:
                        continue
                    dp = abs(pi - pj) % 1.0
                    if min(dp, 1.0 - dp) < phase_tol:
                        seen.add((i, j))
                        n += 1
    return n


def _walk(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield path, d


def report(**sections):
    """A QA report: {"sections": sections, "worst": {metric: worst value}}. Sections are numbers or nested
    dicts (e.g. clips={"walk_a": clip_stats(...)}, overlaps=3, twins=0)."""
    worst = {}
    for path, v in _walk(sections):
        k = path[-1]
        if k not in worst or v > worst[k]:
            worst[k] = v
    return {"sections": sections, "worst": worst}


def check(rep, limits=None):
    """Failure messages ("clips/walk_a/skate_cm_s = 4.2 > 3") for every metric above its limit."""
    lim = dict(DEFAULT_LIMITS if limits is None else limits)
    sections = rep.get("sections", rep) if isinstance(rep, dict) else {}
    fails = []
    for path, v in _walk(sections):
        k = path[-1]
        if k in lim and lim[k] is not None and v > lim[k]:
            fails.append(f"{'/'.join(path)} = {v:.3g} > {lim[k]}")
    return fails


def sample_feet(scene, rigs, frames, bones=("LeftFoot", "RightFoot"), point="tail"):
    """Blender only: {rig name: (left [(x, y, z)], right [...])} world positions of each rig's foot bones
    (point "tail" = ball of the foot, or "head" = ankle) at `frames`. Tries `bones`, then the CMU, MPFB and
    Mixamo names; a rig without feet is skipped."""
    import bpy  # noqa: F401  (Blender-only helper)
    cands = [tuple(bones)] + [b for b in FOOT_BONES if b != tuple(bones)]
    found = {}
    for rig in rigs:
        pb = rig.pose.bones
        for l, r in cands:
            if l in pb and r in pb:
                found[rig.name] = (rig, l, r)
                break
        else:
            print(f"motionqa: {rig.name}: no foot bones, skipped")
    out = {n: ([], []) for n in found}
    keep = scene.frame_current
    for f in frames:
        scene.frame_set(f)
        for n, (rig, l, r) in found.items():
            mw = rig.matrix_world
            for k, b in ((0, l), (1, r)):
                p = mw @ getattr(rig.pose.bones[b], point)
                out[n][k].append((p.x, p.y, p.z))
    scene.frame_set(keep)
    return out
