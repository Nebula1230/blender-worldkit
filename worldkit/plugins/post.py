"""Post-production fragments for reel.json (kind "post"): sound cues and beds, overlay components, music layers.
They are checked when a spec compiles and copied into reel.json; nothing runs in Blender. The post kit
(post/reelcut.py, post/sfx.py, post/music.py, post/overlay/) reads them.

TODO-recheck: the post kit is being extended by the sound/overlay/music helpers. These schemas follow
docs/pipeline.md of 2026-12-01 and are open (strict=False: unknown keys warn, never fail), so new keys pass
until the owners add them here.
"""
from ..registry import P, register

T = "time"
SHOW = P("dict", None, doc="{shots, exclude, from, to, in, out, fade, fade_in, fade_out, opacity}")
STYLE = P("dict", None, doc="CSS overrides (numbers in px)")
SOUND_LIC = "CC0 (library) + procedural"
OVERLAY_LIC = "procedural + OFL (Inter font)"


def _frag(ctx=None, **params):
    return params


_CUE_COMMON = {"sound": P("str", doc="a name in post.sound.sources (library folder data/sfx/<name>/)"),
               "gain_db": P("float", None), "gain_end_db": P("float", None), "gain_jitter_db": P("float", None),
               "pitch": P("any", None, doc="semitones: a number or [lo, hi]"), "pan": P("any", None, doc="0..1 or [lo, hi]"),
               "fade_in": P("float", None), "fade_out": P("float", None), "dur": P("float", None),
               "mute": P("bool", None, doc="follow sound.silences"), "seed": P("int", None)}

register("sound.cue", kind="post", strict=False, cost="post", licence=SOUND_LIC,
         doc="A sound effect: one-shot (at), repeats (times), or a rhythm (every + from/to with jitter). In a shot's "
             "`sound:`, numeric times are seconds into the shot.",
         params={**_CUE_COMMON, "at": P(T, None), "times": P("list", None), "every": P("float", None, range=(0.01, None)),
                 "from": P(T, None), "to": P(T, None), "jitter": P("float", None)},
         example={"sound": "chisel", "every": 0.6, "from": 0.3, "to": 3.5, "pitch": [-1.5, 1.5], "gain_db": -17})(_frag)


def _bed(ctx=None, **params):
    return params


register("sound.bed", kind="post", strict=False, cost="post", licence=SOUND_LIC,
         doc="An ambience bed, looped with crossfades from a random point (defaults to the whole shot in a shot's "
             "`sound:`).",
         params={**_CUE_COMMON, "bed": P("bool", True), "from": P(T, None), "to": P(T, None),
                 "norm": P("str", None, choices=("rms", "peak"))},
         example={"sound": "river", "bed": True, "gain_db": -24, "fade_in": 0.5})(_bed)


def _overlay(name, doc, params, example):
    def frag(ctx=None, **kw):
        return kw
    frag.__qualname__ = f"overlay_{name}"
    register(f"overlay.{name}", kind="post", strict=False, cost="post", licence=OVERLAY_LIC, doc=doc,
             params={**params, "style": STYLE, "show": SHOW}, example=example)(frag)


_overlay("hook", "The opening hook: a kicker line and a title (HTML).",
         {"kicker": P("str", None), "title": P("str", None)}, {"kicker": "ONE STONE", "title": "Where did it <b>go</b>?"})
_overlay("shot_title", "Each shot's `text` as a title; accent_chars coloured with the theme accent.",
         {"texts": P("dict", None), "field": P("str", None), "accent_chars": P("str", None)}, {"show": {"in": 0.3, "out": 0.4}})
_overlay("big_text", "Large accent type from each shot's text (or texts / field).",
         {"texts": P("dict", None), "field": P("str", None)}, {"texts": {"C": "800 YEARS LATER"}})
_overlay("captions", "Phrases of each voice line, timed over the spoken length.",
         {"lead": P("float", None), "tail": P("float", None), "fade": P("float", None)}, {"lead": 0.05})
_overlay("label", "Each shot's `label`: the honesty / source line.", {}, {"show": {"fade": 0.3}})
_overlay("counter", "A counting number (reel clock keys, or local: true for shot time).",
         {"title": P("str", None), "keys": P("list", None), "local": P("bool", None), "ease": P("str", None),
          "format": P("str", None), "template": P("str", None), "sub": P("dict", None)},
         {"title": "BLOCKS", "keys": [["A", 0], ["A.end", 2300000]]})
_overlay("gauge", "A gauge with states (shot time keys by default).",
         {"title": P("str", None), "keys": P("list", None), "ease": P("str", None), "scale": P("any", None),
          "states": P("list", None)}, {"title": "LOAD", "keys": [[0, 0], [3, 2.5]]})
_overlay("inset", "An image inset (SVG/PNG/JPG/WebP) or a generated papyrus, revealed in a direction.",
         {"src": P("str", None), "papyrus": P("dict", None), "reveal": P("dict", None)}, {"src": "map.svg"})
_overlay("ring", "A ring that follows a screen track (OUT/tracks/<seg>.json) with a label.",
         {"windows": P("dict", None), "tracks": P("list", None), "labels": P("dict", None), "radius_scale": P("float", None),
          "radius": P("vec2", None), "pulse": P("any", None), "flip_x": P("bool", None), "fade": P("float", None)},
         {"windows": {"A": [0.5, 3.5]}, "tracks": ["block"], "labels": {"*": "THIS BLOCK"}})
_overlay("route", "A route on a map: an SVG path or smoothed points, a dot advancing per shot.",
         {"viewBox": P("str", None), "path": P("str", None), "points": P("list", None), "path_style": P("dict", None),
          "under": P("list", None), "over": P("list", None), "labels": P("list", None), "dot": P("any", None),
          "progress": P("dict", None)}, {"points": [[10, 10], [60, 40], [90, 90]], "progress": {"B": [0, 1]}})
_overlay("end_card", "The closing card: title (HTML) and a sub line.",
         {"title": P("str", None), "sub": P("str", None)}, {"title": "Follow for part 2", "sub": "Sources in the comments"})


def _music(name, doc, params, example, licence=None):
    def frag(ctx=None, **kw):
        return kw
    frag.__qualname__ = f"music_{name}"
    register(f"music.{name}", kind="post", strict=False, cost="post",
             licence=licence or ("procedural" if name != "sample" else "CC0 (sample library: VCSL)"), doc=doc,
             params={**params, "curve": P("any", None), "level": P("float", None), "id": P("str", None),
                     "about": P("str", None)}, example=example)(frag)


_music("pad", "A sustained chord pad (crossfaded at chord changes).",
       {"partials": P("any", None), "detune": P("any", None), "lfo": P("any", None), "xfade": P("float", None)}, {"level": 0.5})
_music("drone", "A drone on given notes (sine, or an arghul-like double reed: timbre 'arghul').",
       {"curve_scale": P("float", None), "notes": P("list", None), "timbre": P("str", None, choices=("sine", "arghul")),
        "rel": P("list", None), "reed": P("dict", None), "voice_duck": P("float", None)},
       {"notes": [[38, 1.0, 0.0]]})
_music("arp", "An arpeggio over the chord's arp notes.",
       {"pattern": P("list", None), "step": P("float", None), "accents": P("any", None), "pan": P("any", None),
        "echoes": P("list", None), "until": P(T, None)}, {"pattern": [0, 1, 2, 1], "step": 0.5})
_music("bass", "Bass hits on the chord root.", {"hits": P("list", None), "harmonics": P("any", None),
                                                 "attack": P("float", None), "decay": P("float", None)}, {"hits": [[0, 1.0]]})
_music("ticks", "Clock ticks with a rate ramp.", {"from": P(T, None), "to": P(T, None), "ramp": P("list", None),
                                                  "rate": P("list", None)}, {"from": "A", "to": "B", "rate": [2, 6]})
_music("hit", "One accent hit.", {"at": P(T, None), "notes": P("list", None), "decay": P("float", None),
                                  "length": P("float", None)}, {"at": "G", "notes": [[50, 1.0]]})
_music("shimmer", "A high shimmer between two times.", {"from": P(T, None), "to": P(T, None), "fade_in": P("float", None),
                                                        "fade_out": P("float", None), "notes": P("list", None)},
       {"from": "H", "to": "end"})
_music("riser", "A riser into a moment.", {"from": P(T, None), "to": P(T, None), "power": P("float", None),
                                          "cutoff": P("float", None)}, {"from": "F", "to": "G"})
_music("sample", "Recorded CC0 samples as hits, re-pitched notes or loops (sound.sources library).",
       {"mode": P("str", None, choices=("hits", "notes", "loop")), "sound": P("str", None), "hits": P("list", None),
        "notes": P("str", None), "pattern": P("list", None), "step": P("float", None), "octave": P("int", None),
        "pitch_jitter": P("float", None), "gain_jitter": P("float", None), "spread": P("float", None),
        "from": P(T, None), "to": P(T, None), "xfade": P("float", None)}, {"mode": "loop", "sound": "harp"})

# maqam layers (post/maqam.py phrases and rhythms, post/musicinst.py voices); see docs/pipeline.md "music"
_MEL = {"from": P(T, None), "to": P(T, None), "sections": P("list", None), "maqam": P("str", None),
        "mode": P("str", None), "octave": P("int", None), "lo": P("int", None), "hi": P("int", None),
        "density": P("float", None), "rest": P("list", None), "ornaments": P("float", None), "in_gaps": P("bool", None),
        "voice_duck": P("float", None), "pan": P("float", None), "samples": P("dict", None),
        "beat_scale": P("float", None)}
_DRM = {"from": P(T, None), "to": P(T, None), "rhythm": P("str", None), "patterns": P("list", None),
        "ornaments": P("float", None), "fills": P("any", None), "fill_beats": P("float", None),
        "fill_kind": P("str", None, choices=("roll", "triplet", "doum_run")), "fills_in_gaps": P("bool", None),
        "accents": P("any", None), "sync": P("any", None), "humanize": P("float", None), "voice_duck": P("float", None),
        "samples": P("dict", None), "pan": P("float", None), "spread": P("float", None), "beat_scale": P("float", None)}
_music("ney", "Ney (breathy reed flute) in a maqam: taqsim phrases, sustained notes, or a scale walk; per section.",
       {**_MEL, "timbre": P("dict", None)}, {"mode": "taqsim", "maqam": "bayati", "from": "B", "to": "C"})
_music("oud", "Oud (Karplus-Strong double course, wooden body): a riff on an iqa' or taqsim-like phrases, tremolo.",
       {**_MEL, "rhythm": P("str", None), "tremolo": P("float", None), "body": P("bool", None)},
       {"mode": "riff", "rhythm": "maqsum", "from": "D", "to": "E"})
_music("darbuka", "Darbuka on an Egyptian rhythm (maqsum, baladi, saidi, masmoudi...): doum/tek/ka, fills, accents.",
       _DRM, {"rhythm": "maqsum", "fills": "gaps", "from": "D", "to": "G"}, licence="procedural + CC0 (VCSL, optional)")
_music("frame_drum", "Frame drum (bendir/tar): deep doums with snare buzz, usually a sparse pulse (wahda).",
       _DRM, {"rhythm": "wahda", "from": "C", "to": "G"}, licence="procedural + CC0 (VCSL, optional)")
_music("sistrum", "Sistrum jingles: hits per bar, accents (times or 'cuts'), rolls [[from, to]].",
       {"from": P(T, None), "to": P(T, None), "hits": P("list", None), "accents": P("any", None),
        "rolls": P("list", None), "samples": P("dict", None)}, {"accents": "cuts", "rolls": [["A", "A.end"]]})
_music("bed", "An audio file under the score (e.g. post/musicgen.py's AI bed); its licence sidecar is checked "
       "(non-commercial needs WORLDKIT_ALLOW_NONCOMMERCIAL=1).",
       {"file": P("str", None), "at": P(T, None), "fade_in": P("float", None), "fade_out": P("float", None),
        "voice_duck": P("float", None), "required": P("bool", None)},
       {"file": "{out}/music_ai/bed.wav", "level": 0.25}, licence="per file (sidecar); AI beds non-commercial")

# cinematic layers (style "ancient_egypt_epic"): modal chords from music "harmony" (maqam degrees)
_PADP = {"from": P(T, None), "to": P(T, None), "octave": P("int", None), "chords": P("list", None),
         "bars": P("number", None), "changes": P("list", None), "maqam": P("str", None), "attack": P("float", None),
         "release": P("float", None), "xfade": P("float", None), "voices": P("int", None), "detune": P("float", None),
         "voice_duck": P("float", None), "bass": P("bool", None)}
_music("strings", "String-section pad on the modal chords (detuned warm saws, section vibrato).", _PADP,
       {"octave": -1, "level": 0.22})
_music("choir", "Soft choir pad on the modal chords (glottal source through vowel formants a/o/u/e/i).",
       {**_PADP, "vowel": P("str", None, choices=("a", "o", "u", "e", "i"))}, {"vowel": "a", "level": 0.16})
_music("harp", "Harp arpeggios on the modal chords (pattern of chord-tone indices, continuing up by octaves).",
       {"from": P(T, None), "to": P(T, None), "sections": P("list", None), "pattern": P("list", None),
        "step": P("float", None), "octave": P("int", None), "ring": P("float", None), "chords": P("list", None),
        "thin_under_voice": P("bool", None), "voice_duck": P("float", None), "maqam": P("str", None)},
       {"pattern": [0, 1, 2, 3, 4, 5, 4, 3], "step": 0.5})
_music("duduk", "Duduk-like double-reed lead in a maqam: long expressive notes, reed buzz growing with the breath.",
       {**_MEL, "timbre": P("dict", None)}, {"mode": "taqsim", "maqam": "hijaz"})
_music("taiko", "Cinematic low drum (taiko-like) on epic patterns (epic, epic_half, heartbeat or any iqa').",
       _DRM, {"rhythm": "epic_half", "accents": ["G"]})
