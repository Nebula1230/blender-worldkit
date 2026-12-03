"""Modelling light: a sun azimuth that gives a subject's visible faces different brightness (a lit face and a
shaded face read as volume), instead of the same light on both (a flat, white plane).

    from worldkit import lightmodel
    az = lightmodel.best_azimuth(groups, eyes, sun_el=40.0)            # pure: face groups + camera positions
    az = lightmodel.for_object(obj, scene, sun_el=40.0)                # from a mesh and the scene camera
    rep = lightmodel.contrast(groups, eyes, sun_az, sun_el)            # {"ratio", "main", "second", ...}

worldkit.shot: cfg light az="model" re-aims the sequence's sky at the subject named by cfg "light_subject" (a name
or glob) once the camera is placed; sceneqa "flat_light" warns when the two most visible faces of a light subject
get almost the same light (ratio < 1.3). (2026-12-03: shot H's white casing filled the frame as one flat
grey-white plane under a sun lighting both visible faces alike.)

Faces: groups of polygons sharing a direction (normal, area, centre). Irradiance of a face: direct sun
max(0, n . s) plus a sky fill `fill` x (0.5 + 0.5 n_z). Visibility of a face from an eye: area x the cosine to the
eye (front faces only), summed over the camera path. Pure numpy below for_object.
"""
import math

import numpy as np

WANT = (1.6, 3.0)            # lit / shaded face irradiance: a readable volume, not a black side
MIN_MAIN = 0.45              # the most visible face's direct cosine: lit, not grazing
FLAT = 1.3                   # under this ratio a subject reads flat (sceneqa flat_light)


def sun_dir(az_deg, el_deg):
    """Unit vector towards the sun; azimuth measured like worldkit.sky (degrees from +Y towards +X... as sky uses:
    0 = +Y, 90 = +X)."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])


def groups_from(normals, areas, centres, tol_deg=12.0):
    """Cluster faces by normal: [(unit normal, total area, area-weighted centre)], biggest first."""
    n = np.asarray(normals, float)
    a = np.asarray(areas, float)
    c = np.asarray(centres, float)
    ln = np.linalg.norm(n, axis=1)
    keep = (ln > 1e-9) & (a > 0)
    n, a, c = n[keep] / ln[keep, None], a[keep], c[keep]
    order = np.argsort(-a)
    cos_t = math.cos(math.radians(tol_deg))
    out = []
    for i in order:
        for g in out:
            if float(np.dot(g[0], n[i])) >= cos_t:
                g[1] += a[i]
                g[2] += c[i] * a[i]
                break
        else:
            out.append([n[i].copy(), float(a[i]), c[i] * a[i]])
    res = [(g[0], g[1], g[2] / g[1]) for g in out]
    return sorted(res, key=lambda g: -g[1])


def visibility(groups, eyes):
    """Per group: sum over eyes of area x cos(normal, direction to the eye), front-facing only."""
    vis = []
    for n, area, c in groups:
        v = 0.0
        for e in eyes:
            d = np.asarray(e, float) - c
            L = np.linalg.norm(d)
            if L > 1e-9:
                v += area * max(0.0, float(np.dot(n, d / L)))
        vis.append(v)
    return vis


def irradiance(n, s, fill=0.25):
    return max(0.0, float(np.dot(n, s))) + fill * (0.5 + 0.5 * float(n[2]))


def contrast(groups, eyes, sun_az, sun_el, fill=0.25):
    """The two most visible faces' light: {"ratio" (brighter / darker), "main" (direct cosine of the most visible
    face), "share2" (the second face's visibility / the first's), "faces": [(irradiance, visibility)]}; None when
    fewer than one face is seen."""
    vis = visibility(groups, eyes)
    idx = [i for i in np.argsort(vis)[::-1] if vis[i] > 0]
    if not idx:
        return None
    s = sun_dir(sun_az, sun_el)
    e1 = irradiance(groups[idx[0]][0], s, fill)
    main = max(0.0, float(np.dot(groups[idx[0]][0], s)))
    if len(idx) < 2:
        return {"ratio": None, "main": main, "share2": 0.0, "faces": [(e1, vis[idx[0]])]}
    e2 = irradiance(groups[idx[1]][0], s, fill)
    hi, lo = max(e1, e2), max(1e-6, min(e1, e2))
    return {"ratio": hi / lo, "main": main, "share2": vis[idx[1]] / vis[idx[0]],
            "faces": [(e1, vis[idx[0]]), (e2, vis[idx[1]])]}


def score(rep, want=WANT, min_main=MIN_MAIN):
    """Lower is better: the most visible face lit (cosine >= min_main), the ratio inside `want`."""
    if rep is None:
        return 1e9
    pen = 0.0
    if rep["main"] < min_main:
        pen += 10.0 * (min_main - rep["main"]) + 1.0
    r = rep["ratio"]
    if r is not None and rep["share2"] > 0.15:
        if r < want[0]:
            pen += (want[0] - r) * 2.0
        elif r > want[1]:
            pen += (r - want[1]) * 0.5
    return pen


def best_azimuth(groups, eyes, sun_el, current=None, step=5.0, want=WANT, fill=0.25):
    """The sun azimuth (degrees) with the best score; ties go to the one closest to `current` (keep the shot's
    look when it already works)."""
    best = None
    for k in range(int(360 / step)):
        az = k * step
        sc_ = score(contrast(groups, eyes, az, sun_el, fill), want)
        d = 0.0 if current is None else abs((az - current + 180.0) % 360.0 - 180.0) / 180.0
        key = (round(sc_, 3), d)
        if best is None or key < best[0]:
            best = (key, az)
    return best[1]


# ---------------------------------------------------------------- Blender side
def groups_of(obj, tol_deg=12.0):
    """Face groups of a mesh object in world space (evaluated)."""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        n = len(me.polygons)
        nr = np.empty(n * 3, np.float32)
        ce = np.empty(n * 3, np.float32)
        ar = np.empty(n, np.float32)
        me.polygons.foreach_get("normal", nr)
        me.polygons.foreach_get("center", ce)
        me.polygons.foreach_get("area", ar)
        M = np.array(ev.matrix_world, float)
        R = M[:3, :3]
        nw = nr.reshape(-1, 3) @ np.linalg.inv(R)          # normals: inverse-transpose
        cw = ce.reshape(-1, 3) @ R.T + M[:3, 3]
        sx = np.linalg.norm(R, axis=0)
        aw = ar * float(np.prod(sx)) ** (2.0 / 3.0)
        return groups_from(nw, aw, cw, tol_deg)
    finally:
        ev.to_mesh_clear()


def eyes_of(scene, every=5):
    from . import track
    cam = scene.camera
    return [np.array(track.camera_at(cam, f)[0].translation) for f in range(scene.frame_start, scene.frame_end + 1, every)]


def for_object(obj, scene, sun_el, current=None):
    return best_azimuth(groups_of(obj), eyes_of(scene), sun_el, current)
