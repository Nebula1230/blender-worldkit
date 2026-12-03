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


def noise_ladder(render, measure, apply, state, limit=0.5, rungs=3, log=print):
    """Render a frame until it is clean enough: render() once; while measure() (isolated pixels %, or None when it
    cannot be read) is above `limit` and a rung is left, apply(rung) and render() again. state["rung"] carries the
    shot's current rung across frames (later frames start clean). Returns {"speckle", "speckle_first", "noise_rung"}
    or {} when the frame could not be measured."""
    render()
    sp = first = measure()
    while sp is not None and sp > limit and state.get("rung", 0) < rungs:
        state["rung"] = state.get("rung", 0) + 1
        how = apply(state["rung"])
        log(f"NOISE {sp:.2f}% isolated pixels > {limit:g}% -> rung {state['rung']} ({how})")
        render()
        sp = measure()
    if first is None:
        return {}
    if sp is not None and sp > limit:
        log(f"NOISE still {sp:.2f}% isolated pixels at rung {state.get('rung', 0)}")
    return {"speckle": round(sp if sp is not None else first, 2), "speckle_first": round(first, 2),
            "noise_rung": state.get("rung", 0)}
