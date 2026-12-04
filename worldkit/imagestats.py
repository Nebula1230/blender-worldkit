"""Image measures shared by the render workers (inside Blender) and post/stillcheck.py (numpy only, no bpy).

speckle(rgb): % of pixels brighter / darker than the median of their 8 neighbours by more than `thr` luma levels
(0-255). A clean denoised frame measures ~0.05 %; the salt-and-pepper the 2026-12-03 preview kept (shots Q B E F J)
measured 4-20 %.
"""
import numpy as np


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def speckle(rgb, thr=20.0):
    """(bright %, dark %) of isolated pixels in an HxWx3 (or 4) array of 0-255 values."""
    L = luma(np.asarray(rgb, np.float32)[..., :3])
    h, w = L.shape
    p = np.pad(L, 1, mode="edge")
    nb = np.stack([p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    d = L - np.median(nb, axis=0)
    return round(float((d > thr).mean() * 100), 2), round(float((d < -thr).mean() * 100), 2)


LADDER_VERSION = 2   # frame records carry it: version 1 (2026-12-03) had samples at rung 1, despeckle at rung 3


def noise_ladder(render, measure, apply, state, limit=0.5, rungs=3, log=print, step_down=2, clean_frames=4):
    """Render a frame until it is clean enough: render() once; while measure() (isolated pixels %, or None when it
    cannot be read) is above `limit` and a rung is left, apply(rung) and render() again. The rungs go from cheap to
    costly (worldkit/render.py noise_rung: 1 despeckle filter, 2 and 3 more samples), and state carries the shot's
    rung across frames (later frames start clean), plus the way back down: after `clean_frames` frames in a row
    clean with no climb at a rung >= step_down (the costly ones), the next frame tries one rung lower; a frame that
    has to climb right after such a step doubles the clean frames the next try needs (at most 32). 2026-12-04 final:
    one speckled frame kept shot B at 4x samples for its other 118 frames (127 s a frame), and the free despeckle
    was the last rung. Returns {"speckle", "speckle_first", "noise_rung", "noise_climbs", "noise_ladder"} or {}
    when the frame could not be measured."""
    render()
    sp = first = measure()
    climbs = 0
    while sp is not None and sp > limit and state.get("rung", 0) < rungs:
        state["rung"] = state.get("rung", 0) + 1
        climbs += 1
        how = apply(state["rung"])
        log(f"NOISE {sp:.2f}% isolated pixels > {limit:g}% -> rung {state['rung']} ({how})")
        render()
        sp = measure()
    if first is None:
        return {}
    rung = state.get("rung", 0)
    if sp is not None and sp > limit:
        log(f"NOISE still {sp:.2f}% isolated pixels at rung {rung}")
    if climbs:
        state["clean"] = 0
        if state.pop("stepped", False):                  # the step down did not hold: wait longer next time
            state["need"] = min(32, state.get("need", clean_frames) * 2)
    elif sp is not None and sp <= limit and rung >= step_down:
        state.pop("stepped", None)
        state["clean"] = state.get("clean", 0) + 1
        if state["clean"] >= state.get("need", clean_frames):
            state["rung"], state["clean"], state["stepped"] = rung - 1, 0, True
            log(f"NOISE {state.get('need', clean_frames)} clean frames at rung {rung}: next frame at rung {rung - 1} "
                f"({apply(rung - 1)})")
    else:
        state.pop("stepped", None)
    return {"speckle": round(sp if sp is not None else first, 2), "speckle_first": round(first, 2),
            "noise_rung": rung, "noise_climbs": climbs, "noise_ladder": LADDER_VERSION}
