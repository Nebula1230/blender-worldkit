#!/usr/bin/env python3
"""Sound effects for a reel, from the spec's "sound" section: CC0 library + providers + procedural fallback.

    sfx.py fetch    [--spec reel.json]              download the spec's sources (sound + music) into the library (CC0 / PD only)
    sfx.py search   commons|freesound QUERY [-n 20]  list CC0/PD candidates (title, licence, duration)
    sfx.py render   [--spec reel.json]              -> OUT/sfx_stem.wav, OUT/sfx_cues.json, OUT/SOUND_CREDITS.md
    sfx.py foley    [--spec ...] [--film F] [--force]  optional AI ambience beds (MMAudio via post/foley.py, GPU)
    sfx.py check    FINAL.mp4 [--spec ...]          loudness (EBU R128), true peak, clipping, cue timing

Library: <engine>/data/sfx (or $WORLDKIT_SFX, or spec sound.library), one folder per sound name holding audio files
plus a <file>.json sidecar (title, author, licence, source, url). `render` uses library files when a sound has them,
else the procedural generator (sfxgen.py), so the build never fails. Only CC0 / public-domain files are fetched.

"sound": {
  "seed": 11,
  "sources": {"thud": {"commons": ["File:Dull thud.ogg"], "procedural": "thud"},          # where each sound comes from
              "chisel": {"freesound": {"query": "chisel stone", "max": 3}, "procedural": "chisel"},
              "harp": {"github": {"repo": "sgossner/VCSL", "license": "CC0", "paths": ["Chordophones/.../X.wav"]}},
              "river": {"commons": [...], "trim": [2, 22], "procedural": "river"}},
  "cues": [{"sound": "thud", "at": "land+0.02", "gain_db": -4, "pan": 0.5},                   # one-shot
           {"sound": "chisel", "every": 0.6, "from": "quarry+0.3", "to": "quarry.end-0.3", "jitter": 0.06,
            "pitch": [-2, 2], "gain_db": -16, "gain_end_db": -22, "gain_jitter_db": 3, "pan": [0.3, 0.7]},  # repeated
           {"sound": "river", "bed": true, "from": "nile", "to": "nile.end", "gain_db": -20,
            "fade_in": 0.6, "fade_out": 0.8}],                                                  # looped bed
  "silences": [["land-0.35", "land+0.45"]],          # beds and repeats muted (cue "mute": false to keep one)
  "spaces": {"crypt": {"times": [["moon", "moon.end"]], "rt60": 3.0, "predelay": 0.03, "wet": 0.35}},
                                                     # room acoustics: a cue starting inside a space's times plays in
                                                     # its reverb (cue "space": "<name>" or "none" to choose)
  "foley": {"enabled": false, "beds": [{"from": "nile", "to": "nile.end", "prompt": "...", "gain_db": -18}]}
}
Cue options for detail and immersion (any cue): "lowpass"/"highpass" Hz (distance, through a wall), "reverse": true
(a clock running backwards, debris flying back together), "slice": [min_s, max_s] (each event a random window of a
long recording: one take of assorted creaks gives many), "pan": {"from": 0.2, "to": 0.8} (moves across the event or
the bed: something passing by); beds "wide": true (left and right from different parts of the recording: around
the listener, not a point in the middle), "gain_end_db" (a bed swells or recedes across its span). A source "use":
"<folder>" reads another sound's files (several trims of one long recording).

Sound that follows the picture: the spec's top-level "marks" name moments on screen ({"burst": 23.8, "doors":
"rain+5.2"}) and any cue time can use them ("burst+0.1"): in a continuous shot the events are not at the cuts.
What no CC0 recording gives (close rain on stone / puddle / metal / wood, something cracking or shattering, things
flying past, a passing neon hum, an electric flash) comes from sfxgen's physical models (drops, fracture, shatter,
whoosh, hum_pass, arc), set with "params"; "variant": n gives the same model another object (a second lamp rings
differently), "variants": 1 renders one take (a long bed). A one-shot over 20 s without "dur" / "slice" is refused.

Freesound needs a free API key in ~/.config/worldkit/freesound_token (chmod 600): https://freesound.org/apiv2/apply
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reelspec import REPO, Spec, clock  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None

SR = 48000
# Wikimedia asks automated clients for a descriptive User-Agent with a project URL, and for a slow request rate
UA = "worldkit-reel-post/1.0 (https://github.com/Nebula1230/blender-worldkit; CC0 sound fetch) python-urllib"
PACE = 1.5                     # seconds between requests to the same host
AUDIO = (".wav", ".flac", ".ogg", ".oga", ".mp3", ".aif", ".aiff", ".opus")
FREE_LICENCES = re.compile(r"^(cc0|cc-zero|public domain|pd\b|pd-|creative commons 0|http://creativecommons.org/publicdomain/zero)", re.I)
# Lingua Libre files (File:LL-Q<item> (<lang>)-<speaker>-<word>.wav) are CC0 word pronunciations: a search for
# "water dripping" finds a person saying it (2026-12-08, the loop room's drips)
SPOKEN_WORD = re.compile(r"^File:LL-Q\d+")
TOKEN = os.path.expanduser("~/.config/worldkit/freesound_token")


def library_dir(S):
    return os.environ.get("WORLDKIT_SFX") or S.rel(S.d.get("sound", {}).get("library")) or os.path.join(os.environ.get("WORLDKIT_DATA") or os.path.join(REPO, "data"), "sfx")


_LAST = {}


def http(url, data=None, tries=5):
    """GET with pacing per host and backoff on 429/5xx (Wikimedia rate-limits bursts) and on a dropped connection
    (a 91 MB recording broke off at 79 MB: IncompleteRead, reset, timeout)."""
    import socket
    import time
    from http.client import IncompleteRead
    host = urllib.parse.urlparse(url).netloc
    wait = _LAST.get(host, 0) + PACE - time.time()
    if wait > 0:
        time.sleep(wait)
    for k in range(tries):
        _LAST[host] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, data, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            wait = min(30.0, float(e.headers.get("Retry-After") or 0) or 2.0 * (k + 1) ** 2)
            print(f"  (HTTP {e.code}, retrying in {wait:.0f} s)", flush=True)
            time.sleep(wait)
        except (IncompleteRead, ConnectionError, socket.timeout, urllib.error.URLError) as e:
            if k == tries - 1:
                raise
            wait = 2.0 * (k + 1) ** 2
            print(f"  ({type(e).__name__}, retrying in {wait:.0f} s)", flush=True)
            time.sleep(wait)


def save_with_credit(dest_dir, fname, blob, meta):
    os.makedirs(dest_dir, exist_ok=True)
    p = os.path.join(dest_dir, fname)
    with open(p, "wb") as fh:
        fh.write(blob)
    json.dump(meta, open(p + ".json", "w"), indent=1)
    return p


# ---------------------------------------------------------------------- providers
class Commons:
    """Wikimedia Commons: files by title, licence checked at download time (CC0 / public domain only). No key."""
    API = "https://commons.wikimedia.org/w/api.php"

    def info(self, titles):
        q = {"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|size|extmetadata|mediatype",
             "iiextmetadatafilter": "LicenseShortName|Artist|Credit|ImageDescription", "titles": "|".join(titles)}
        d = json.loads(http(self.API + "?" + urllib.parse.urlencode(q)))
        return [p for p in d.get("query", {}).get("pages", {}).values() if "imageinfo" in p]

    def search(self, query, n=20):
        q = {"action": "query", "format": "json", "generator": "search", "gsrsearch": f"filetype:audio {query}",
             "gsrnamespace": 6, "gsrlimit": min(50, n * 3), "prop": "imageinfo", "iiprop": "url|size|extmetadata",
             "iiextmetadatafilter": "LicenseShortName|Artist"}
        d = json.loads(http(self.API + "?" + urllib.parse.urlencode(q)))
        out = []
        for p in d.get("query", {}).get("pages", {}).values():
            ii = p["imageinfo"][0]
            lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
            if FREE_LICENCES.search(lic):
                out.append((p["title"], lic, f"{ii.get('size', 0) / 1e6:.1f} MB"))
        return out[:n]

    def fetch(self, name, spec, dest):
        have = {}
        for j in glob.glob(os.path.join(dest, "*.json")):          # already downloaded: no request at all
            have[json.load(open(j)).get("title")] = os.path.basename(j)[:-5]
        todo = [t for t in spec if t not in have]
        got = [have[t] for t in spec if t in have]
        if not todo:
            return got
        for p in self.info(todo):
            ii = p["imageinfo"][0]
            md = ii.get("extmetadata", {})
            lic = md.get("LicenseShortName", {}).get("value", "")
            if SPOKEN_WORD.search(p["title"]):
                print(f"  {name}: {p['title']} refused (a Lingua Libre recording: someone saying the word, not the "
                      "sound)")
                continue
            if not FREE_LICENCES.search(lic):
                print(f"  {name}: {p['title']} refused (licence {lic!r} is not CC0 / public domain)")
                continue
            fname = re.sub(r"[^\w.\-]+", "_", p["title"][5:])
            if os.path.exists(os.path.join(dest, fname)):
                got.append(fname)
                continue
            artist = re.sub(r"<[^>]+>", "", md.get("Artist", {}).get("value", "")).strip()
            save_with_credit(dest, fname, http(ii["url"]), {
                "title": p["title"], "author": artist or "unknown", "license": lic, "source": "Wikimedia Commons",
                "url": ii.get("descriptionurl", ii["url"])})
            got.append(fname)
        return got


class Freesound:
    """Freesound API (CC0 filter). Needs ~/.config/worldkit/freesound_token; the key is never printed or logged."""
    API = "https://freesound.org/apiv2/search/text/"

    @staticmethod
    def key():
        if not os.path.exists(TOKEN):
            return None
        return open(TOKEN).read().strip() or None

    def _search(self, query, n):
        key = self.key()
        if not key:
            return None
        q = {"query": query, "filter": 'license:"Creative Commons 0"', "page_size": n,
             "fields": "id,name,username,license,previews,duration,url"}
        url = self.API + "?" + urllib.parse.urlencode(q)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Authorization": f"Token {key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read()).get("results", [])

    def search(self, query, n=20):
        res = self._search(query, n)
        if res is None:
            missing_key()
            return []
        return [(f"{r['id']} {r['name']}", r["license"].rsplit("/", 2)[-2] if "/" in r["license"] else r["license"],
                 f"{r['duration']:.1f} s") for r in res]

    def fetch(self, name, spec, dest):
        res = self._search(spec["query"], spec.get("max", 3))
        if res is None:
            missing_key()
            return []
        got = []
        for r in res:
            if "publicdomain/zero" not in r["license"]:
                continue
            fname = f"fs{r['id']}.mp3"
            if not os.path.exists(os.path.join(dest, fname)):
                save_with_credit(dest, fname, http(r["previews"]["preview-hq-mp3"]), {
                    "title": r["name"], "author": r["username"], "license": "CC0", "source": "Freesound",
                    "url": r["url"]})
            got.append(fname)
        return got


class GitHub:
    """Files from a public repository with a declared CC0 / PD licence (e.g. sgossner/VCSL, CC0)."""

    def fetch(self, name, spec, dest):
        if not FREE_LICENCES.search(spec.get("license", "")):
            print(f"  {name}: github source refused (licence {spec.get('license')!r} is not CC0 / public domain)")
            return []
        got = []
        for path in spec["paths"]:
            fname = re.sub(r"[^\w.#\-]+", "_", os.path.basename(path))
            if not os.path.exists(os.path.join(dest, fname)):
                url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec.get('ref', 'master')}/" + urllib.parse.quote(path)
                save_with_credit(dest, fname, http(url), {
                    "title": os.path.basename(path), "author": spec.get("author", spec["repo"].split("/")[0]),
                    "license": spec["license"], "source": f"github.com/{spec['repo']}",
                    "url": f"https://github.com/{spec['repo']}/blob/{spec.get('ref', 'master')}/{path}"})
            got.append(fname)
        return got


PROVIDERS = {"commons": Commons, "freesound": Freesound, "github": GitHub}


_WARNED = []


def missing_key():
    if _WARNED:
        return
    _WARNED.append(1)
    print("  freesound: skipped, no API key. To enable it: create a free account at https://freesound.org, apply for an\n"
          "  API key at https://freesound.org/apiv2/apply (any name/description), then save the key alone in\n"
          "  ~/.config/worldkit/freesound_token and run `chmod 600 ~/.config/worldkit/freesound_token`.")


def fetch_sources(S):
    """Sound-library entries to fetch: the spec's sound.sources plus the music section's (and its style's) sources,
    which sample-backed music layers use (sound.sources wins on a shared name)."""
    import musicstyles
    srcs = dict(musicstyles.expand(S.d.get("music") or {}).get("sources") or {})
    srcs.update(S.d.get("sound", {}).get("sources", {}))
    return srcs


def cmd_fetch(S):
    lib = library_dir(S)
    srcs = fetch_sources(S)
    for name, src in srcs.items():
        dest = os.path.join(lib, name)
        for prov, cls in PROVIDERS.items():
            if prov not in src:
                continue
            try:
                got = cls().fetch(name, src[prov], dest)
                print(f"{name}: {prov} {len(got)} file(s)", flush=True)
            except Exception as e:                       # network/provider trouble never breaks the build
                print(f"{name}: {prov} failed ({type(e).__name__}: {e}); procedural fallback stays available")
    print(f"library: {lib}")


# ---------------------------------------------------------------------- audio I/O
def decode(ff, path, trim=None):
    args = [ff, "-v", "error"]
    if trim:
        args += ["-ss", str(trim[0]), "-to", str(trim[1])]
    args += ["-i", path, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    raw = subprocess.run(args, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def write_wav(ff, path, x):
    subprocess.run([ff, "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-", "-c:a", "pcm_f32le", path],
                   input=np.ascontiguousarray(x, np.float32).tobytes(), check=True)


def as_stereo(x):
    return np.stack([x, x], 1) if x.ndim == 1 else x


class Library:
    """Sound name -> list of variants (stereo float32 @ 48 kHz) + credit records."""

    def __init__(self, S, ff):
        self.S, self.ff, self.dir = S, ff, library_dir(S)
        self.srcs = S.d.get("sound", {}).get("sources", {})
        self.cache, self.used = {}, {}

    def files(self, name):
        d = os.path.join(self.dir, self.srcs.get(name, {}).get("use", name))
        fs = sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(AUDIO))
        only = self.srcs.get(name, {}).get("files")
        if only:
            fs = [f for f in fs if any(re.search(p, os.path.basename(f)) for p in only)]
        return fs

    def get(self, name, n_proc=4):
        if name in self.cache:
            return self.cache[name]
        src = self.srcs.get(name, {})
        fs = self.files(name)
        if fs:
            out = [decode(self.ff, f, src.get("trim")) for f in fs]
            self.used[name] = [dict(json.load(open(f + ".json")) if os.path.exists(f + ".json") else
                                    {"title": os.path.basename(f), "license": "unknown (local file)", "source": "local"},
                                    file=os.path.relpath(f, self.dir)) for f in fs]
        else:
            import sfxgen
            kind = src.get("procedural", name)
            if kind in sfxgen.NEEDS_RECORDING and not src.get("allow_procedural"):
                print(f"  sound {name!r}: no recording in {os.path.join(self.dir, name)} and a procedural {kind!r} "
                      f"sounds fake: its cues are skipped (`sfx.py fetch` with a provider key, a local file, or "
                      f"\"allow_procedural\": true in sound.sources.{name})")
                self.used[name] = []
                self.cache[name] = []
                return []
            seed = int(self.S.d.get("sound", {}).get("seed", 0)) * 1000 + 101 * int(src.get("variant", 0))
            out = [as_stereo(sfxgen.generate(kind, SR, seed=seed + k, **src.get("params", {})))
                   for k in range(int(src.get("variants", n_proc)))]   # a long bed needs one take
            self.used[name] = [{"title": f"procedural '{kind}'", "license": "generated (CC0)", "source": "post/sfxgen.py"}]
        self.cache[name] = out
        return out


# ---------------------------------------------------------------------- rendering
def resample(x, ratio):
    """Pitch by resampling (ratio > 1 = higher and shorter)."""
    if abs(ratio - 1) < 1e-6:
        return x
    n = int(len(x) / ratio)
    src = np.arange(n) * ratio
    return np.stack([np.interp(src, np.arange(len(x)), x[:, c]) for c in range(2)], 1).astype(np.float32)


def level(x, mode):
    if mode == "rms":
        r = np.sqrt((x.astype(np.float64) ** 2).mean()) + 1e-9
        return x * (10 ** (-20 / 20) / r)
    m = np.abs(x).max() + 1e-9
    return x * (10 ** (-1 / 20) / m)


def pan_gains(p):
    return min(1.0, 2 * (1 - p)), min(1.0, 2 * p)


def loop_to(x, n, rng, xf):
    if len(x) >= n:
        o = int(rng.uniform(0, len(x) - n)) if len(x) > n else 0
        return x[o:o + n].copy()
    out = np.zeros((n, 2), np.float32)
    pos, k = 0, int(rng.uniform(0, max(1, len(x) // 2)))
    seg = x[k:]
    ramp = np.linspace(0, 1, xf, dtype=np.float32)[:, None]
    while pos < n:
        m = min(len(seg), n - pos)
        piece = seg[:m].copy()
        if pos > 0 and m > xf:
            piece[:xf] *= ramp
            out[pos - xf:pos] *= ramp[::-1]
            out[pos - xf:pos] += piece[:xf]
            piece = piece[xf:]
            out[pos:pos + len(piece)] += piece
            pos += len(piece)
        else:
            out[pos:pos + m] += piece
            pos += m
        seg = x
    return out


def rnd(rng, v, default=0.0):
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        return float(rng.uniform(v[0], v[1]))
    return float(v)


def shape(x, c):
    """A cue's tone: "lowpass" / "highpass" (Hz, 2nd-order slopes) and "reverse"."""
    if c.get("reverse"):
        x = x[::-1].copy()
    lp, hp = c.get("lowpass"), c.get("highpass")
    if not (lp or hp) or len(x) < 2:
        return x
    m = 1 << int(np.ceil(np.log2(len(x) + 8192)))       # a power of two (raw lengths FFT ~50x slower) with room
    f = np.fft.rfftfreq(m, 1 / SR)                      # for the filter's ringing, so nothing wraps round
    h = np.ones_like(f)
    if lp:
        h /= np.sqrt(1 + (f / lp) ** 4)
    if hp:
        h /= np.sqrt(1 + (hp / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(np.fft.rfft(x, m, axis=0) * h[:, None], m, axis=0)[:len(x)].astype(np.float32)


def take_slice(x, rng, span):
    """A random window of span = [min_s, max_s] seconds from a long recording, with 10 ms edges."""
    n = min(len(x), int(rnd(rng, span) * SR))
    o = int(rng.uniform(0, len(x) - n)) if len(x) > n else 0
    y = x[o:o + n].copy()
    e = min(len(y) // 2, int(0.01 * SR))
    if e:
        y[:e] *= np.linspace(0, 1, e, dtype=np.float32)[:, None]
        y[-e:] *= np.linspace(1, 0, e, dtype=np.float32)[:, None]
    return y


def pan_of(c, rng):
    """A cue's pan: a number, a random range [a, b], or a move {"from": a, "to": b} (returned as a pair)."""
    p = c.get("pan")
    if isinstance(p, dict):
        return (float(p.get("from", 0.5)), float(p.get("to", 0.5)))
    return rnd(rng, p, 0.5)


_IR_KEYS = ("rt60", "predelay", "low", "damp", "early", "width")
_IRS = {}


def space_ir(sp, seed=0):
    """A space's impulse response (stereo, unit energy per channel), from musicinst.hall_ir; built once per space
    (`sfx.py check` renders the stem ~70 times)."""
    key = (seed,) + tuple(sp.get(k) for k in _IR_KEYS)
    if key not in _IRS:
        import musicinst as mi
        ir = mi.hall_ir(SR, seed=seed, **{k: sp[k] for k in _IR_KEYS if k in sp}).astype(np.float64)
        _IRS[key] = ir / (np.sqrt((ir ** 2).sum(0, keepdims=True)) + 1e-12)
    return _IRS[key]


def reverberate(x, sp, seed=0):
    """x (n, 2) through a space: dry * x + wet * (x convolved with the space's IR), cut to n samples. Only the spans
    where the bus has sound are convolved, each on its own (a room's cues fill ~9 s of a 70 s reel; a loop's first
    room plays at both ends): FFTs 8x smaller."""
    ir = space_ir(sp, seed)
    n = len(x)
    on = np.flatnonzero(np.any(x != 0, axis=1))
    out = sp.get("dry", 1.0) * x
    if not len(on):
        return out.astype(np.float32)
    cut = np.flatnonzero(np.diff(on) > len(ir)) + 1          # silences longer than the IR split the work
    for run in np.split(on, cut):
        a, b = int(run[0]), int(run[-1]) + 1
        m = 1 << int(np.ceil(np.log2(b - a + len(ir))))
        w = np.fft.irfft(np.fft.rfft(x[a:b].astype(np.float64), m, axis=0) * np.fft.rfft(ir, m, axis=0), m, axis=0)
        e = min(n, a + m)
        out[a:e] += sp.get("wet", 0.25) * w[:e - a]
    return out.astype(np.float32)


# 2026-12-08: the loop room's moon splash took a 48 s bathtub recording whole as a one-shot (76 s once pitched
# down) and played it under every room after it
LONG_ONE_SHOT = 20.0


class Cues:
    def __init__(self, S, tl, lib):
        self.S, self.tl, self.lib = S, tl, lib
        self.at = clock(tl, S.voice_lines(), S.d.get("marks"))
        self.sec = S.d.get("sound", {})
        self.loop = S.loop_tail() if hasattr(S, "loop_tail") else 0.0
        self.N = int(round((tl["total"] + self.loop) * SR))    # a loop: beds run on past the end (folded at the mix)
        self.sil = [(self.at(a), self.at(b)) for a, b in self.sec.get("silences", [])]
        self.spaces = {k: [(self.at(a), self.at(b)) for a, b in v.get("times", [])]
                       for k, v in self.sec.get("spaces", {}).items()}

    def space(self, c, t):
        """The space a cue plays in: its "space" ("none" = dry), else the space whose times hold its start."""
        want = c.get("space", "auto")
        if want != "auto":
            if want not in (None, "none") and want not in self.spaces:
                raise KeyError(f"cue {c.get('sound')!r}: no space {want!r} in sound.spaces")
            return None if want in (None, "none") else want
        for k, wins in self.spaces.items():
            if any(a - 1e-6 <= t < b for a, b in wins):
                return k
        return None

    def events(self, ci, c):
        """A cue -> list of (time, rng) for one-shots/repeats, or [] for beds."""
        rng = np.random.default_rng([int(self.sec.get("seed", 0)), ci])
        if c.get("bed"):
            return []
        if "at" in c:
            return [(self.at(c["at"]), rng)]
        if "times" in c:
            return [(self.at(t), np.random.default_rng([int(self.sec.get("seed", 0)), ci, k])) for k, t in enumerate(c["times"])]
        a, b, ev = self.at(c["from"]), self.at(c["to"]), []
        k, t = 0, a
        while t < b - 1e-9:
            r = np.random.default_rng([int(self.sec.get("seed", 0)), ci, k])
            ev.append((t + rnd(r, c.get("jitter") and [-c["jitter"], c["jitter"]]), r))
            k += 1
            t = a + k * c["every"]
        return ev

    def mute_window(self, n0, n1):
        w = np.ones(n1 - n0, np.float32)
        r = int(0.02 * SR)
        for a, b in self.sil:
            i, j = int(a * SR) - n0, int(b * SR) - n0
            if j <= 0 or i >= len(w):
                continue
            w[max(0, i):max(0, min(len(w), j))] = 0
            if i - r > 0:
                w[max(0, i - r):i] *= np.linspace(1, 0, i - max(0, i - r))
            if j > 0 and j + r < len(w):
                w[j:j + r] *= np.linspace(0, 1, r)
        return w[:, None]

    def place(self, out, x, t, gain_db, pan, fi, fo, mute):
        i = int(round(t * SR))
        if i >= self.N or i + len(x) <= 0:
            return None
        x = x * (10 ** (gain_db / 20))
        n = len(x)
        if isinstance(pan, tuple):                        # a move across the sound
            p = np.linspace(pan[0], pan[1], n, dtype=np.float32)
            x = x * np.stack([np.minimum(1, 2 * (1 - p)), np.minimum(1, 2 * p)], 1)
        else:
            gl, gr = pan_gains(pan)
            x = x * np.array([gl, gr], np.float32)
        if fi:
            m = min(n, int(fi * SR))
            x[:m] *= np.linspace(0, 1, m, dtype=np.float32)[:, None]
        if fo:
            m = min(n, int(fo * SR))
            x[n - m:] *= np.linspace(1, 0, m, dtype=np.float32)[:, None]
        a, b = max(0, i), min(self.N, i + n)
        seg = x[a - i:b - i]
        if mute:
            seg = seg * self.mute_window(a, b)
        out[a:b] += seg
        return i

    def render(self, only=None, skip=None):
        dry = np.zeros((self.N, 2), np.float32)
        buses = {}

        def bus(c, t):
            k = self.space(c, t)
            if k is None:
                return dry
            if k not in buses:
                buses[k] = np.zeros((self.N, 2), np.float32)
            return buses[k]
        log = []
        for ci, c in enumerate(self.sec.get("cues", [])):
            if (only is not None and ci != only) or ci == skip:
                continue
            var = self.lib.get(c["sound"])
            if not var:                                   # no usable source (Library.get said why)
                log.append({"cue": ci, "sound": c["sound"], "kind": "skipped", "why": "no recording"})
                continue
            if c.get("bed"):
                rng = np.random.default_rng([int(self.sec.get("seed", 0)), ci])
                a, b = self.at(c["from"]), self.at(c["to"])
                to_end = self.loop and str(c["to"]).strip() == "end"
                if to_end:                                # through the seam: on into the tail, no fade-out there
                    b += self.loop
                src = level(var[int(rng.integers(len(var)))], c.get("norm", "rms"))
                if c.get("reverse"):
                    src = src[::-1].copy()
                src = resample(src, 2 ** (rnd(rng, c.get("pitch")) / 12))
                n = int((b - a) * SR)
                x = loop_to(src, n, rng, int(0.4 * SR))
                if c.get("wide"):                         # the right channel from another part of the recording
                    r2 = np.random.default_rng([int(self.sec.get("seed", 0)), ci, 7919])
                    h = len(src) // 2                     # half a recording away, even when it barely covers the bed
                    other = loop_to(src, n + h, r2, int(0.4 * SR))[h:]
                    x = np.stack([x.mean(1), other.mean(1)], 1).astype(np.float32)
                x = shape(x, {k: v for k, v in c.items() if k != "reverse"})   # filter the bed, not the whole take
                if "gain_end_db" in c:                    # a bed can swell or recede: gain_db -> gain_end_db
                    x = x * (10 ** (np.linspace(0, c["gain_end_db"] - c.get("gain_db", -20), len(x)) / 20)
                             ).astype(np.float32)[:, None]
                i = self.place(bus(c, a), x, a, c.get("gain_db", -20), pan_of(c, rng), c.get("fade_in", 0.5),
                               0.0 if to_end else c.get("fade_out", 0.5), c.get("mute", True))
                log.append({"cue": ci, "sound": c["sound"], "kind": "bed", "t": a, "to": b, "sample": i,
                            "space": self.space(c, a)})
                continue
            evs = self.events(ci, c)
            for k, (t, rng) in enumerate(evs):
                src = var[int(rng.integers(len(var)))]
                if c.get("slice"):
                    src = take_slice(src, rng, c["slice"])
                x = level(shape(resample(src, 2 ** (rnd(rng, c.get("pitch")) / 12)), c), c.get("norm", "peak"))
                if c.get("dur"):
                    x = x[:int(c["dur"] * SR)]
                elif len(x) > LONG_ONE_SHOT * SR:          # a whole field recording as one hit: never meant
                    raise ValueError(f"cue {ci} ({c['sound']!r}): one event is {len(x) / SR:.0f} s long (the whole "
                                     f"recording); give it \"dur\" or \"slice\", or make it a \"bed\"")
                g0 = c.get("gain_db", -6)                 # repeats can ramp: gain_db -> gain_end_db over the events
                g0 += (c.get("gain_end_db", g0) - g0) * (k / max(1, len(evs) - 1))
                g = g0 + rnd(rng, c.get("gain_jitter_db") and [-c["gain_jitter_db"], 0])
                i = self.place(bus(c, t), x, t, g, pan_of(c, rng), c.get("fade_in", 0.0), c.get("fade_out", 0.05),
                               c.get("mute", "every" in c))
                if i is not None:
                    log.append({"cue": ci, "sound": c["sound"], "kind": "repeat" if "every" in c else "one-shot",
                                "t": round(t, 4), "sample": i, "len": len(x), "gain_db": round(g, 2),
                                "space": self.space(c, t)})
        out = dry
        for k, x in buses.items():                        # each room's cues through its own acoustics
            out += reverberate(x, self.sec["spaces"][k], seed=int(self.sec.get("seed", 0)))
        return out, log


def foley_beds(S):
    """AI ambience beds made by `sfx.py foley` (OUT/foley/*.wav + .json), as bed cues."""
    out = []
    for p in sorted(glob.glob(S.o("foley", "*.wav"))):
        meta = json.load(open(p + ".json")) if os.path.exists(p + ".json") else {}
        out.append((p, meta))
    return out


def cmd_render(S):
    tl = S.timeline()
    ff = S.ffmpeg()
    lib = Library(S, ff)
    cues = Cues(S, tl, lib)
    stem, log = cues.render()
    ai = []
    for p, meta in foley_beds(S):                         # AI-generated beds, placed at their recorded time
        x = decode(ff, p)
        i = int(round(meta.get("t", 0) * SR))
        g = 10 ** (meta.get("gain_db", -18) / 20)
        b = min(len(stem), i + len(x))
        stem[i:b] += x[:b - i] * g
        ai.append(meta)
        log.append({"cue": None, "sound": "AI foley", "kind": "bed", "t": meta.get("t", 0), "sample": i, "ai": True})
    peak = float(np.abs(stem).max())
    if peak > 0.98:
        stem *= 0.98 / peak
        print(f"sfx: stem peaked at {peak:.2f}; scaled to 0.98 (lower the cue gains)")
    write_wav(ff, S.o("sfx_stem.wav"), stem)
    json.dump({"sr": SR, "cues": log}, open(S.o("sfx_cues.json"), "w"), indent=1)
    credits = [{"sound": k, **f} for k, v in lib.used.items() for f in v]
    for m in ai:
        credits.append({"sound": "AI foley", "title": m.get("prompt", ""), "license": "AI-generated sound (MMAudio)",
                        "source": "post/foley.py"})
    json.dump(credits, open(S.o("credits_sfx.json"), "w"), indent=1)
    write_credits(S)
    n1 = sum(1 for e in log if e["kind"] not in ("bed", "skipped"))
    nb = sum(1 for e in log if e["kind"] == "bed")
    skipped = sorted({e["sound"] for e in log if e["kind"] == "skipped"})
    print(f"sfx: {n1 + nb} events ({n1} hits, {nb} beds), {len(lib.used)} sounds -> {S.o('sfx_stem.wav')}"
          + (f"; cues skipped (no recording): {', '.join(skipped)}" if skipped else ""))


def write_credits(S):
    """OUT/SOUND_CREDITS.md from OUT/credits_*.json (sfx, music, voice)."""
    rows = {}
    for p in sorted(glob.glob(S.o("credits_*.json"))):
        part = os.path.basename(p)[8:-5]
        rows[part] = json.load(open(p))
    lines = ["# Sound credits", "", f"Reel: {S.name}. Every recorded sound is CC0 / public domain; AI-generated sound "
             "is labelled as such.", ""]
    for part, items in rows.items():
        lines += [f"## {part}", "", "| Sound | File / title | Author | Licence | Source |", "|---|---|---|---|---|"]
        seen = set()
        for it in items:
            key = (it.get("sound"), it.get("title"))
            if key in seen:
                continue
            seen.add(key)
            url = urllib.parse.quote(it["url"], safe=":/?=&%") if it.get("url") else None
            src = f"[{it.get('source', '')}]({url})" if url else it.get("source", "")
            lines.append(f"| {it.get('sound', '')} | {it.get('title', '')} | {it.get('author', '')} | {it.get('license', '')} | {src} |")
        lines.append("")
    open(S.o("SOUND_CREDITS.md"), "w").write("\n".join(lines))


# ---------------------------------------------------------------------- AI foley (optional, GPU machine)
def cmd_foley(S, film, force):
    F = S.d.get("sound", {}).get("foley", {})
    if not (F.get("enabled") or force):
        print("foley: skipped (off by default; set sound.foley.enabled or pass --force on the GPU machine)")
        return 0
    tools = os.environ.get("WORLDKIT_TOOLS", os.path.join(REPO, "tools"))
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from worldkit import toolenv
    if not toolenv.python(os.path.join(tools, "MMAudio")):
        print(f"foley: skipped, MMAudio not installed under {tools} (scripts/gpu_cloud_setup.sh --with-mmaudio on the GPU machine)")
        return 0
    if not os.path.exists(film):
        print(f"foley: skipped, no film at {film} (run reelcut.py edit first)")
        return 0
    at = clock(S.timeline(), S.voice_lines(), S.d.get("marks"))
    ff = S.ffmpeg()
    os.makedirs(S.o("foley"), exist_ok=True)
    work = tempfile.mkdtemp(prefix="foley_", dir=S.out)
    try:
        for k, b in enumerate(F.get("beds", [])):
            a, e = at(b["from"]), at(b["to"])
            clip, made = os.path.join(work, f"in{k}.mp4"), os.path.join(work, f"out{k}.mp4")
            subprocess.run([ff, "-v", "error", "-y", "-ss", f"{a:.3f}", "-to", f"{e:.3f}", "-i", film, "-an", clip], check=True)
            subprocess.run([sys.executable, os.path.join(HERE, "foley.py"), clip, made, "--prompt", b["prompt"],
                            "--negative", F.get("negative", "music, speech"), "--seed", str(F.get("seed", 42) + k)],
                           check=True, env=S.env())
            wav = S.o("foley", f"bed_{k:02d}.wav")
            subprocess.run([ff, "-v", "error", "-y", "-i", made, "-vn", "-ac", "2", "-ar", str(SR), wav], check=True)
            json.dump({"t": a, "to": e, "prompt": b["prompt"], "gain_db": b.get("gain_db", -18),
                       "label": "AI-generated sound (MMAudio)"}, open(wav + ".json", "w"), indent=1)
            print(f"foley: bed {k} {a:.2f}-{e:.2f}s -> {wav}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


# ---------------------------------------------------------------------- QA
def ebur128(ff, path):
    err = subprocess.run([ff, "-hide_banner", "-nostats", "-i", path, "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    summ = err[err.rfind("Summary:"):]
    get = lambda k: float(re.search(k + r":\s+(-?[\d.]+|-inf)", summ).group(1)) if re.search(k + r":\s+(-?[\d.]+)", summ) else None
    return {"I_LUFS": get("I"), "LRA_LU": get("LRA"), "true_peak_dBTP": get("Peak")}


def click_passes(samples, gap):
    """Events -> passes where events in one pass are more than `gap` samples apart (greedy, by time): a click test
    with two clicks inside one search window measures the wrong click (2026-12-08: 49 of the loop room's 172 events
    had a neighbour within 100 ms; 18 were reported up to 99 ms off)."""
    passes, last = [], []
    for i in sorted(range(len(samples)), key=lambda i: samples[i]):
        for k, t in enumerate(last):
            if samples[i] - t > gap:
                passes[k].append(i)
                last[k] = samples[i]
                break
        else:
            passes.append([i])
            last.append(samples[i])
    return passes


def click_test(S, ff, events, tol):
    import reelcut
    cut = reelcut.Cut(S)
    M = reelcut.merged(reelcut.MIX, S.d.get("mix"))
    n = int(round(S.timeline()["total"] * SR))
    events = [e for e in events if 0 <= e["sample"] < n]
    w = int(0.1 * SR)
    work = tempfile.mkdtemp(prefix="clicks_", dir=S.out)

    def mixed(sig, k):
        stem = os.path.join(work, f"clicks{k}.wav")
        write_wav(ff, stem, sig)
        enc = os.path.join(work, f"mix{k}.m4a")
        subprocess.run([ff, "-v", "error", "-y", "-i", S.o(M["music"]), "-i", S.o(M["voice"]), "-i", stem,
                        "-filter_complex", cut.mix_graph(M, 0, 1, 2), "-map", "[a]", "-c:a", "aac", "-b:a",
                        M["audio_bitrate"], enc], check=True)
        return decode(ff, enc).mean(1)
    lags = np.zeros(len(events))
    try:
        base = mixed(np.zeros((n, 2), np.float32), "base")      # without clicks: the difference isolates them
        for p, idx in enumerate(click_passes([e["sample"] for e in events], 2 * w)):
            clicks = np.zeros((n, 2), np.float32)
            for i in idx:
                clicks[events[i]["sample"]] = 0.95
            y = mixed(clicks, p)
            m = min(len(y), len(base))
            d = np.abs(y[:m] - base[:m])
            for i in idx:
                i0 = events[i]["sample"]
                lo, hi = max(0, i0 - w), min(len(d), i0 + w)
                lags[i] = (lo + int(np.argmax(d[lo:hi])) - i0) / SR
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"events": len(lags), "worst_ms": round(float(np.abs(lags).max()) * 1000, 2) if len(lags) else 0.0,
            "median_ms": round(float(np.median(lags)) * 1000, 2) if len(lags) else 0.0,
            "within_1_frame": int((np.abs(lags) <= tol).sum())}


def cmd_check(S, final, fps):
    ff = S.ffmpeg()
    rep = {"final": ebur128(ff, final)}
    narrated = bool(S.timeline().get("voice"))              # a reel without narration has a silent voice track
    if narrated and os.path.exists(S.o("voice_track.wav")):
        rep["voice"] = ebur128(ff, S.o("voice_track.wav"))
    mix = decode(ff, final)
    rep["clipped_samples"] = int((np.abs(mix) >= 0.999).sum())
    rep["sample_peak_dBFS"] = round(float(20 * np.log10(np.abs(mix).max() + 1e-12)), 2)
    rep["duration_s"] = round(len(mix) / SR, 3)
    # cue timing. Each one-shot (and the first hit of each repeat) is rendered alone; its onset (first 150 ms) is
    # cross-correlated with the final mix within +-80 ms of the planned time. The normalised correlation tells how
    # clearly the cue stands out: diffuse sounds under beds/voice (swells, risers, soft creaks) cannot be located in
    # the mix and are reported but not judged. Placement in the stem is checked exactly: stem - (all other cues) = cue.
    tl = S.timeline()
    lib = Library(S, ff)
    cues = Cues(S, tl, lib)
    log = json.load(open(S.o("sfx_cues.json")))["cues"] if os.path.exists(S.o("sfx_cues.json")) else []
    tol, worst, res = 1.0 / fps, 0.0, []
    mono = mix.mean(1)
    full, _ = cues.render()
    done = set()
    for e in log:
        if e["kind"] in ("bed", "skipped") or e["cue"] is None or e["cue"] in done:
            continue
        done.add(e["cue"])
        alone, _ = cues.render(only=e["cue"])
        others = full - alone
        rest, _ = cues.render(skip=e["cue"])
        placed = float(np.abs(others - rest).max()) < 1e-4            # stem minus the others is exactly this cue
        a = alone.mean(1)
        i0 = max(0, e["sample"])
        ref = a[i0:i0 + int(0.15 * SR)]
        w = int(0.08 * SR)
        lo, hi = max(0, i0 - w), min(len(mono), i0 + len(ref) + w)
        tgt = mono[lo:hi]
        if len(ref) < 64 or len(tgt) < len(ref) or not np.any(ref):
            continue
        nfft = 1 << int(np.ceil(np.log2(len(tgt) + len(ref))))
        xc = np.fft.irfft(np.fft.rfft(tgt, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)[:len(tgt) - len(ref) + 1]
        csum = np.concatenate([[0], np.cumsum(tgt.astype(np.float64) ** 2)])
        energy = np.sqrt(csum[len(ref):] - csum[:-len(ref)]) * np.sqrt((ref.astype(np.float64) ** 2).sum()) + 1e-12
        ncc = xc / energy[:len(xc)]
        k = int(np.argmax(ncc))
        lag = (lo + k - i0) / SR
        conf = float(ncc[k])
        clear = conf >= 0.5
        if clear:
            worst = max(worst, abs(lag))
        res.append({"cue": e["cue"], "sound": e["sound"], "t": e["t"], "lag_ms": round(float(lag) * 1000, 1),
                    "corr": round(conf, 2), "placed_exactly": placed,
                    "ok": bool(placed and (abs(lag) <= tol if clear else True)), "judged_in_mix": clear})
    rep["cues"] = res
    # click test: the same mix chain (ducking, limiter, AAC) with every cue replaced by a 1-sample click at its time;
    # each click must come out within one frame of where it was planned (covers repeats and diffuse cues too)
    rep["click_test"] = click_test(S, ff, [e for e in log if e["kind"] != "bed" and e.get("sample") is not None], tol)
    rep["cue_worst_ms"] = round(worst * 1000, 1)
    rep["cue_tolerance_ms"] = round(tol * 1000, 1)
    sp = S.d.get("mix", {})
    rep["pass"] = {
        "voice_-14_LUFS": (not narrated) or (rep.get("voice") is not None
                                             and abs(rep["voice"]["I_LUFS"] - sp.get("voice_lufs", -14)) <= 0.5),
        "true_peak": rep["final"]["true_peak_dBTP"] is not None and rep["final"]["true_peak_dBTP"] <= sp.get("true_peak", -1.5),
        "no_clipping": rep["clipped_samples"] == 0,
        "cues_placed_exactly": all(r["placed_exactly"] for r in res),
        # timing = exact placement in the stem + the click test through the real mix chain; the in-mix correlation
        # of the actual sounds is informative only (quiet or slow-attack cues under voice and music can't be located)
        "cues_within_1_frame": rep["click_test"]["within_1_frame"] == rep["click_test"]["events"]}
    json.dump(rep, open(S.o("sound_check.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != "cues"}, indent=1, default=float))
    for r in res:
        state = ("OK" if r["ok"] else "LATE/EARLY") if r["judged_in_mix"] else "diffuse in the mix (stem placement only)"
        print(f"  cue {r['cue']:3d} {r['sound']:12s} t={r['t']:7.3f}s lag {r['lag_ms']:+6.1f} ms corr {r['corr']:.2f} "
              f"stem {'exact' if r['placed_exactly'] else 'WRONG'}  {state}")
    return 0 if all(rep["pass"].values()) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "search", "render", "foley", "check"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--spec")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--film")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "search":
        prov, q = a.args[0], " ".join(a.args[1:])
        for row in PROVIDERS[prov]().search(q, a.n):
            print(" | ".join(row))
        return 0
    S = Spec(a.spec)
    if np is None and a.cmd in ("render", "check"):
        py = S.voice_python()
        if os.path.abspath(py) == os.path.abspath(sys.executable) or os.environ.get("_REELSFX_REEXEC"):
            sys.exit("sfx.py needs numpy: set $REEL_PYTHON or tools.python")
        env = dict(os.environ, _REELSFX_REEXEC="1")
        sys.exit(subprocess.run([py, os.path.abspath(__file__), *sys.argv[1:], "--spec", S.path], env=env).returncode)
    if a.cmd == "fetch":
        cmd_fetch(S)
    elif a.cmd == "render":
        cmd_render(S)
    elif a.cmd == "foley":
        return cmd_foley(S, os.path.abspath(a.film or S.o("film.mp4")), a.force)
    elif a.cmd == "check":
        return cmd_check(S, os.path.abspath(a.args[0]), S.fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
