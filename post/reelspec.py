"""The reel spec (reel.json) shared by reelcut.py, music.py, pipeline.py (and read by overlay/overlay.mjs).

One JSON file describes a reel: shots (order, durations, voice lines, on-screen texts), render segments and their
transitions, the voice, the music, the text layer and the mix. Nothing in the post kit knows a shot id: every
shot-dependent choice is in the spec. Paths in the spec are relative to the spec file.

Spec location: a path argument, else $REEL_SPEC. $REEL_OUT overrides the spec's out_dir (tests, variants).

Time expressions (anywhere the spec gives a time on the reel's clock):
    12.5            seconds from the start of the reel
    "nile"          start of shot "nile"           "nile.end"   its end (start + dur)
    "land-0.35"     0.35 s before shot "land"      "end-2.5"    2.5 s before the end of the reel
    "land.say-0.3"  0.3 s before the land line's words actually start (OUT/voice_lines.json: J-cut flow included)
    "land-0.35-0.05" offsets chain left to right
    "burst+0.1"     0.1 s after the mark "burst": the spec's "marks" name moments in the picture,
                    {"burst": 23.9, "doors": "rain+5.4"} (a continuous shot's events are not at its cuts)
"""
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def spec_path(arg=None):
    p = arg or os.environ.get("REEL_SPEC")
    if not p:
        sys.exit("no reel spec: pass reel.json (or --spec reel.json) or set $REEL_SPEC")
    p = os.path.abspath(os.path.expanduser(p))
    if not os.path.exists(p):
        sys.exit(f"reel spec not found: {p}")
    return p


class Spec:
    def __init__(self, path=None):
        self.path = spec_path(path)
        self.dir = os.path.dirname(self.path)
        self.d = json.load(open(self.path))
        d = self.d
        self.name = d.get("name") or os.path.splitext(os.path.basename(self.path))[0]
        self.fps = d.get("fps", 30)
        self.size = tuple(d.get("size", (1080, 1920)))
        self.out = os.path.abspath(os.environ["REEL_OUT"]) if os.environ.get("REEL_OUT") else self.rel(d.get("out_dir", "out_reel"))
        self.frames = d.get("frames", "{seg}/frames/f_*.png")
        self.shots = d["shots"]
        self.segs = d["segments"]
        self.voice = {**d.get("narrator", {}), **d.get("voice", {})}
        self.tools = d.get("tools", {})

    def rel(self, p):
        """Spec-relative path (absolute and ~ paths are kept)."""
        if p is None:
            return None
        p = os.path.expanduser(p)
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.dir, p))

    def o(self, *parts):
        return os.path.join(self.out, *parts)

    def timeline(self):
        p = self.o("timeline.json")
        if not os.path.exists(p):
            sys.exit(f"{p} missing: run `reelcut.py timeline` first")
        return json.load(open(p))

    # ------------------------------------------------------------------ tools
    def tool_dirs(self):
        """$WORLDKIT_TOOLS, the spec's tools.dir, <engine>/tools, next to this script (reelpost.py's order + spec)."""
        out = []
        for r in (os.environ.get("WORLDKIT_TOOLS"), self.rel(self.tools.get("dir")), os.path.join(REPO, "tools"), HERE):
            if r and os.path.isdir(r) and r not in out:
                out.append(r)
        return out

    def find_tool(self, *rel):
        for r in self.tool_dirs():
            if os.path.exists(os.path.join(r, *rel)):
                return os.path.join(r, *rel)
        return None

    def ffmpeg(self):
        return (os.environ.get("WORLDKIT_FFMPEG") or self.rel(self.tools.get("ffmpeg")) or self.find_tool("ffmpeg", "ffmpeg")
                or shutil.which("ffmpeg") or sys.exit("ffmpeg not found: set WORLDKIT_FFMPEG / WORLDKIT_TOOLS or tools.dir"))

    def loop_tail(self):
        """Seconds of audio rendered past the end and folded onto the start, for a reel that loops (spec "loop":
        true, or {"crossfade": S}); 0 for a reel that ends. Music and sound beds run through the seam instead of
        fading out and in again at every replay (reelcut mix_graph folds them)."""
        lp = self.d.get("loop")
        if not lp:
            return 0.0
        w = float(lp.get("crossfade", 2.0)) if isinstance(lp, dict) else 2.0
        if w <= 0:
            raise ValueError(f"loop crossfade {w}: seconds > 0")
        return w

    def voice_lines(self):
        """OUT/voice_lines.json ([start, duration, file, ...] per line, real starts after the voice flow) or None."""
        p = self.o("voice_lines.json")
        try:
            return json.load(open(p)) if os.path.exists(p) else None
        except ValueError:
            return None

    def voices_dir(self):
        """Kokoro model folder: $REEL_VOICES, tools.voices, <tool dir>/voices."""
        for c in (os.environ.get("REEL_VOICES"), self.rel(self.tools.get("voices")), self.find_tool("voices")):
            if c and os.path.isdir(c):
                return c
        sys.exit("Kokoro models not found: set $REEL_VOICES or tools.voices (kokoro-v1.0.onnx + voices-v1.0.bin)")

    def voice_python(self):
        """Python with kokoro_onnx + soundfile (+ numpy, for music.py): $REEL_PYTHON, tools.python, else this one."""
        for c in (os.environ.get("REEL_PYTHON"), self.rel(self.tools.get("python"))):
            if c and os.path.exists(c):
                return c
        return sys.executable

    def env(self):
        """Environment for child tools (reelpost.py reads WORLDKIT_FFMPEG / WORLDKIT_TOOLS)."""
        e = dict(os.environ)
        e["WORLDKIT_FFMPEG"] = self.ffmpeg()
        dirs = self.tool_dirs()
        if dirs and "WORLDKIT_TOOLS" not in e:
            e["WORLDKIT_TOOLS"] = dirs[0]
        e["REEL_SPEC"] = self.path
        return e


# ---------------------------------------------------------------------- time expressions
_T = re.compile(r"^\s*([A-Za-z_][\w]*)(\.end|\.say)?((?:\s*[+-]\s*(?:\d+(?:\.\d*)?|\.\d+))*)\s*$")
_OFF = re.compile(r"([+-])\s*(\d+(?:\.\d*)?|\.\d+)")


def when(x, starts, durs=None, total=None, says=None):
    """Time expression -> seconds (see the module doc). "shot.say": when the shot's voice line actually starts
    (after the voice step's flow / J-cuts), so a silence or a hit can sit just before the words, wherever they land."""
    if isinstance(x, (int, float)):
        return float(x)
    m = _T.match(str(x))
    if not m:
        raise ValueError(f"bad time expression {x!r}")
    name, end, offs = m.groups()
    if name == "end":
        base = total
    elif name == "start":
        base = 0.0
    elif end == ".say":
        if not says or name not in says:
            raise ValueError(f"time expression {x!r}: no voice line for shot {name!r}")
        base = says[name]
    elif name in starts:
        base = starts[name] + ((durs or {}).get(name, 0.0) if end else 0.0)
    else:
        raise ValueError(f"time expression {x!r}: no shot {name!r} (shots: {', '.join(starts)})")
    if base is None:
        raise ValueError(f"time expression {x!r} needs the reel total")
    for sign, off in _OFF.findall(offs or ""):      # applied left to right: "land-0.35-0.05" == (land - 0.35) - 0.05
        base = base + float(off) if sign == "+" else base - float(off)
    return base


def clock(tl, voice_lines=None, marks=None):
    """when() bound to a timeline.json (and OUT/voice_lines.json for "shot.say": the lines' real starts; without
    it, the timeline's planned starts). marks: the spec's "marks", {name: time expression}: moments in the picture
    ("burst": 23.9, "doors": "rain+5.4") that any time expression can name like a shot ("burst+0.1"); each may use
    the shots and the marks before it. A continuous shot's events are not at its cuts (2026-12-08: the loop room's
    statue burst 2.4 s before the sound timed from the shot), so sound and music hit the marks."""
    durs = {s["id"]: s["dur"] for s in tl["shots"]}
    says = {}
    planned = [v for v in tl.get("voice", [])]
    for k, v in enumerate(planned):
        shot = v[3] if len(v) > 3 else None
        if shot:
            says.setdefault(shot, float(v[0]))
            if voice_lines and k < len(voice_lines):
                says[shot] = float(voice_lines[k][0])
    starts = dict(tl["starts"])
    for name, x in (marks or {}).items():
        if name in starts or name in ("start", "end") or not re.match(r"^[A-Za-z_]\w*$", name):
            raise ValueError(f"mark {name!r}: a mark needs its own name (not a shot, 'start' or 'end')")
        starts[name] = when(x, starts, durs, tl["total"], says)
    return lambda x: when(x, starts, durs, tl["total"], says)
