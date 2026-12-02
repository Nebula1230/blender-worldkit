"""Style presets for post/music.py (pure Python): a period / regional sound as one word in the spec.

    "music": {"style": "ancient_egypt", "curves": {...}, "layers": [{"id": "ney", "type": "ney", "sections": [...]}]}

`expand(music)` returns the full section: the style's tempo, maqam, master, curves, sources and layers, with the
spec's own values on top:
  - scalars and dicts (bpm, maqam, master, ai_bed...) are merged, the spec winning key by key;
  - curves: a spec curve replaces the style curve of the same name;
  - layers: a spec layer whose "id" matches a style layer is merged into it (same place in the order);
    {"id": ..., "off": true} removes it; layers with a new id (or none) are appended in spec order;
  - sources (sound library entries for sample-backed layers) are merged by name.
A future video sets the style and its edit-driven events (curves, sections, accents, silences); everything else has
working defaults. Add a style by adding an entry to STYLES (data only).
"""
import copy

VCSL = "sgossner/VCSL"
_DARB = "Membranophones/Struck Membranophones/Darbuka/"
_FRAME = "Membranophones/Struck Membranophones/Frame Drum/"

STYLES = {
    "ancient_egypt": {
        "about": "Ancient-Egypt colour: arghul-like reed drone, ney taqsim in maqam, oud ostinato, darbuka and frame "
                 "drum on Egyptian rhythms (maqsum, wahda), sistrum accents. Melodic + drone, no Western chords.",
        "bpm": 100, "seed": 7,
        "maqam": {"tonic": 62, "name": "hijaz"},           # D; changes: [[time, name], ...]
        "curves": {
            "drone": [[0, 0.8], ["end-2.5", 0.6], ["end", 0.0]],
            "ney": [[0, 0.8], ["end", 0.8]],
            "oud": [[0, 0.6], ["end", 0.6]],
            "drums": [[0, 0.6], ["end", 0.6]],
            "frame": [[0, 0.6], ["end", 0.6]],
            "sistrum": [[0, 0.5], ["end", 0.5]]},
        "layers": [
            {"id": "drone", "type": "drone", "timbre": "arghul", "curve": "drone", "curve_scale": 1.0,
             "rel": [[-24, 1.0], [-17, 0.4]], "level": 0.06},
            {"id": "ney", "type": "ney", "curve": "ney", "mode": "taqsim", "level": 0.11, "voice_duck": 0.6},
            {"id": "oud", "type": "oud", "curve": "oud", "mode": "riff", "rhythm": "maqsum", "level": 0.45,
             "voice_duck": 0.8},
            {"id": "darbuka", "type": "darbuka", "curve": "drums", "rhythm": "maqsum", "ornaments": 0.25,
             "fills": "cuts", "level": 0.30, "samples": {"sound": "darbuka_strokes", "map": "auto"}},
            {"id": "frame_drum", "type": "frame_drum", "curve": "frame", "rhythm": "wahda", "level": 0.2,
             "samples": {"sound": "frame_drum", "map": "auto"}},
            {"id": "sistrum", "type": "sistrum", "curve": "sistrum", "hits": [[0, 1.0], [2, 0.6]],
             "accents": "cuts", "level": 0.07},
        ],
        "master": {"peak": 0.8, "lowpass": 9000, "highpass": 40, "fade_out": 2.5,
                   "loudness": {"I": -24, "TP": -5, "LRA": 9}},
        # sound library entries the sample-backed layers may use (`sfx.py fetch` downloads them; CC0 only).
        # Without them (or offline) the layers synthesise their strokes: the score never depends on a download.
        "sources": {
            "darbuka_strokes": {"github": {"repo": VCSL, "license": "CC0", "author": "Versilian Studios (VCSL)",
                                           "paths": [f"{_DARB}Darbuka_{i}_hit_vl2_rr{r}.wav"
                                                     for i in range(1, 6) for r in (1, 2)]}},
            "frame_drum": {"github": {"repo": VCSL, "license": "CC0", "author": "Versilian Studios (VCSL)",
                                      "paths": [f"{_FRAME}HDrumL_Hit_v2_rr1_Sum.wav", f"{_FRAME}HDrumL_Hit_v2_rr2_Sum.wav",
                                                f"{_FRAME}HDrumL_Hit_v3_rr1_Sum.wav", f"{_FRAME}HDrumS_Hit_v2_rr1_Sum.wav",
                                                f"{_FRAME}HDrumL_HitMuted_v2_rr1_Sum.wav"]}},
            "ney_rec": {"freesound": {"query": "ney flute", "max": 4}},
            "oud_rec": {"freesound": {"query": "oud single note", "max": 6}}},
        # prompt for the optional AI bed (post/musicgen.py, non-commercial projects only)
        "ai_bed": {"prompt": "ancient Egyptian ambient soundscape, slow ney flute, low reed drone, desert wind, "
                             "cinematic, sparse, no drums, no vocals", "negative": "vocals, drums, modern synth, beat",
                   "backend": "stable-audio", "seed": 1, "gain_db": -10},
    },
}


def styles():
    return sorted(STYLES)


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def expand(music):
    """The music section with its style's defaults filled in (see the module doc). No style: returned unchanged."""
    name = music.get("style")
    if not name:
        return music
    if name not in STYLES:
        raise ValueError(f"music: unknown style {name!r} (known: {', '.join(STYLES)})")
    base = copy.deepcopy(STYLES[name])
    spec = {k: v for k, v in music.items() if k not in ("layers", "curves", "sources")}
    out = _merge({k: v for k, v in base.items() if k not in ("layers", "curves", "sources")}, spec)
    out["curves"] = {**base.get("curves", {}), **copy.deepcopy(music.get("curves", {}))}
    out["sources"] = {**base.get("sources", {}), **copy.deepcopy(music.get("sources", {}))}
    layers = [dict(x) for x in base.get("layers", [])]
    ids = {x["id"]: i for i, x in enumerate(layers)}
    extra = []
    for x in music.get("layers", []):
        i = ids.get(x.get("id"))
        if i is not None:
            layers[i] = None if x.get("off") else _merge(layers[i], x)
        elif not x.get("off"):
            extra.append(copy.deepcopy(x))
    out["layers"] = [x for x in layers if x is not None] + extra
    return out
