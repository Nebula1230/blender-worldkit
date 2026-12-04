#!/usr/bin/env python3
"""Rendered GPU frames -> finished reel, in one resumable command driven by the reel spec.

    pipeline.py FRAMES_ROOT [--spec reel.json] [--step N] [--from STEP] [--only a,b] [--skip a,b] [--force a,b|all]
                [--jobs 4] [--list] [--dry-run]

FRAMES_ROOT holds the GPU output, one folder per segment: FRAMES_ROOT/<seg>/frames/f_####.png (+ <seg>/tracks.json),
and the AI passes' frames when there: <seg>/realism/frames (post/realism.py), <seg>/upscale/frames (post/upscale.py).
Each segment is graded from the best complete one (upscale > realism > render; WORLDKIT_FRAMES_SOURCE=render or
realism opts out), through OUT/frames_view/<seg>/frames.
Steps, in order (OUT is the spec's out_dir, or $REEL_OUT):
  timeline  reelcut.py timeline                       -> OUT/timeline.json
  voice     reelcut.py voice   (Kokoro)               -> OUT/voice_track.wav, OUT/voice_lines.json
  music     music.py           (spec "music")         -> OUT/music_pad.wav
  measure   reelpost.py measure (shot match)          -> OUT/grade.json   (kept once it exists: it holds hand edits)
  render    reelpost.py render --step N (RIFE if N=2) -> OUT/graded/<seg>.mp4   (only segments whose input changed;
            N per segment from its frames' numbering: realism frames are every frame, a step-2 render every 2nd)
  tracks    reelcut.py tracks                         -> OUT/tracks/<seg>.json
  overlay   node overlay/overlay.mjs                  -> OUT/overlay/o_####.png
  edit      reelcut.py edit --clips OUT/graded        -> OUT/film.mp4
  foley     sfx.py foley   (AI, off by default)       -> OUT/foley/*.wav   (needs MMAudio on a GPU: skips cleanly)
  sfx       sfx.py render  (spec "sound")             -> OUT/sfx_stem.wav, OUT/SOUND_CREDITS.md
  final     reelcut.py final                          -> OUT/<name>.mp4   (audio-only changes reuse the video stream)

Resumable: every step records a fingerprint of its inputs in OUT/pipeline.json and is skipped when the fingerprint
and its outputs are unchanged. --force re-runs steps anyway; --from STEP forces that step and every later one;
--only / --skip select steps. --step forces the frame step of every segment; without it each segment's step comes
from its frames' numbering (f_0000, f_0002, ... = 2), else spec grade.step, else 1.
Spec "grade": {"step": 2, "measure": [extra reelpost measure args], "render": [extra reelpost render args]}.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reelspec import Spec  # noqa: E402
import reelpost  # noqa: E402  (pick_frames: the frames the grade reads, realism ones when complete)

STEPS = ["timeline", "voice", "music", "measure", "render", "tracks", "overlay", "edit", "foley", "sfx", "final"]


def fp(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def file_fp(*paths):
    """(size, mtime) of files (missing -> None): cheap change detection."""
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append([os.path.basename(p), st.st_size, int(st.st_mtime)])
        except OSError:
            out.append([os.path.basename(p), None])
    return out


def frame_step(paths):
    """The frame step of a sequence from its numbering (f_0000, f_0002, ... -> 2): the most common gap, None for
    fewer than 2 frames. 2026-12-04: the spec's grade.step 2 (the GPU rendered every 2nd frame) was applied to the
    realism frames too, which the realism pass writes at every frame: RIFE would have doubled those shots' length."""
    nums = sorted(reelpost.frame_no(os.path.basename(p), i) for i, p in enumerate(paths))
    gaps = [b - a for a, b in zip(nums, nums[1:]) if b > a]
    return max(set(gaps), key=gaps.count) if gaps else None


def by_step(steps):
    """{seg: step} -> [(step, [segs])], in segment order within each step."""
    out = {}
    for seg, st in steps.items():
        out.setdefault(st, []).append(seg)
    return sorted(out.items())


def jload(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.S = Spec(a.spec)
        S = self.S
        self.frames = os.path.abspath(a.frames_root)
        self.G = S.d.get("grade", {})
        self.step = a.step                    # forces every segment; else each one's own (seg_step)
        self.state_path = S.o("pipeline.json")
        os.makedirs(S.out, exist_ok=True)
        self.state = jload(self.state_path, {})
        self._step_noted = set()
        self.env = S.env()
        self.py = sys.executable
        self.node = os.environ.get("REEL_NODE", "node")

    # ------------------------------------------------------------------ helpers
    def run(self, cmd):
        print("+", " ".join(os.path.basename(c) if i < 2 else c for i, c in enumerate(cmd)), flush=True)
        if not self.a.dry_run:
            subprocess.run(cmd, check=True, env=self.env)

    def reelcut(self, *args):
        self.run([self.py, os.path.join(HERE, "reelcut.py"), *args, "--spec", self.S.path])

    def reelpost(self, *args):
        self.run([self.py, os.path.join(HERE, "reelpost.py"), *args])

    def seg_frames(self, seg):
        """The frames the grade will read, best first: the AI upscale's (post/upscale.py, <seg>/upscale/frames) when
        it covers the frames it was made from, the realism pass's when complete (reelpost.pick_frames), else the
        render's (spec "frames" layout)."""
        render = sorted(glob.glob(os.path.join(self.frames, self.S.frames.format(seg=seg))))
        d = reelpost.pick_frames(os.path.join(self.frames, seg))
        if render and os.path.dirname(render[0]) == os.path.abspath(d):
            used = render
        else:
            used = [os.path.join(d, n) for n in reelpost.frames_in(d)] if os.path.isdir(d) else []
            used = used or render
        up = os.path.join(self.frames, seg, "upscale", "frames")
        if used and os.path.isdir(up) and os.environ.get("WORLDKIT_FRAMES_SOURCE", "auto") == "auto":
            names = reelpost.frames_in(up)
            if names and {os.path.basename(f) for f in used} <= set(names):
                return [os.path.join(up, n) for n in names]
            if names:
                print(f"  {seg}: upscale frames incomplete ({len(names)}/{len(used)}): not used")
        return used

    def frames_view(self):
        """OUT/frames_view/<seg>/frames -> each segment's chosen frames folder (seg_frames): reelpost measure and
        render read this root, so the choice made here (upscale > realism > render) is the one they grade."""
        root = self.S.o("frames_view")
        for seg in self.segs():
            f = self.seg_frames(seg)
            if not f:
                continue
            link = os.path.join(root, seg, "frames")
            os.makedirs(os.path.dirname(link), exist_ok=True)
            target = os.path.dirname(os.path.abspath(f[0]))
            if os.path.islink(link) and os.readlink(link) == target:
                continue
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(target, link)
        return root

    def seg_fp(self, seg):
        f = self.seg_frames(seg)
        return [len(f), file_fp(f[0], f[-1]) if f else None, int(max(os.path.getmtime(x) for x in f)) if f else None,
                os.path.basename(os.path.dirname(os.path.dirname(f[0]))) if f else None]

    def seg_step(self, seg):
        """--step when given, else the step the segment's frames are numbered with, else the spec's grade.step."""
        if self.step:
            return self.step
        got = frame_step(self.seg_frames(seg))
        spec = self.G.get("step", 1)
        if got and got != spec and seg not in self._step_noted:
            self._step_noted.add(seg)
            print(f"  {seg}: frames numbered every {got} (spec grade.step {spec}): step {got}")
        return got or spec

    def sec(self, key):
        return self.S.d.get(key, {})

    # ------------------------------------------------------------------ steps: (fingerprint, outputs, action)
    def tl(self):
        return jload(self.S.o("timeline.json"), {})

    def plan_timeline(self):
        d = self.S.d
        return (fp(d["shots"], d["segments"], d.get("fps"), self.S.voice.get("gap")), [self.S.o("timeline.json")],
                lambda: self.reelcut("timeline"))

    def plan_voice(self):
        return (fp(self.tl().get("voice"), self.S.voice), [self.S.o("voice_track.wav"), self.S.o("voice_lines.json")],
                lambda: self.reelcut("voice"))

    def plan_music(self):
        t = self.tl()
        # the voice lines too: maqam layers duck under the narration and put fills / ornaments in its gaps
        return (fp(t.get("starts"), t.get("total"), self.sec("music"), file_fp(self.S.o("voice_lines.json")),
                   file_fp(*sorted(glob.glob(self.S.o("music_ai", "*.wav"))))), [self.S.o("music_pad.wav")],
                lambda: self.run([self.py, os.path.join(HERE, "music.py"), "--spec", self.S.path]))

    def segs(self):
        return [s["seg"] for s in self.S.segs]

    def check_frames(self):
        missing = [s for s in self.segs() if not self.seg_frames(s)]
        if missing:
            sys.exit(f"no frames for segment(s) {missing}: expected {os.path.join(self.frames, self.S.frames)}")

    def plan_measure(self):
        g = self.S.o("grade.json")
        # once grade.json exists it is kept (it holds hand edits): re-measure with --force measure
        # re-measured when the segment list changes (measure keeps hand edits); otherwise kept
        return (("measured:" + ",".join(self.segs())) if os.path.exists(g) else "missing", [g],
                lambda: (self.check_frames(), self.reelpost("measure", self.frames_view(), "--json", g, "--shots", ",".join(self.segs()),
                                                            *(["--continuity", json.dumps(self.S.d["continuity"])]
                                                              if self.S.d.get("continuity") else []),
                                                            *self.G.get("measure", []))))

    def render_fps(self):
        """Per segment: its frames, its own grade entry + the shared look/finish, step, size, extra args."""
        g = jload(self.S.o("grade.json"), {}) or {}
        shared = {k: g.get(k) for k in ("look", "finish", "target", "match", "limits")}
        return {s: fp(self.seg_fp(s), (g.get("shots") or {}).get(s), shared, self.seg_step(s), self.S.size,
                      self.G.get("render", []))
                for s in self.segs()}

    def plan_render(self):
        want = self.render_fps()
        done = self.state.get("render_segs", {})
        outs = [self.S.o("graded", s + ".mp4") for s in self.segs()]
        force = self.forced("render")
        todo = [s for s in self.segs() if force or done.get(s) != want[s] or not os.path.exists(self.S.o("graded", s + ".mp4"))]

        def act():
            self.check_frames()
            if not todo:
                return
            for step, segs in by_step({s: self.seg_step(s) for s in todo}):     # one reelpost call per frame step
                self.reelpost("render", self.frames_view(), self.S.o("graded"), "--json", self.S.o("grade.json"),
                              "--shots", ",".join(segs), "--step", str(step), "--fps", str(self.S.fps),
                              "--size", "x".join(map(str, self.S.size)), *self.G.get("render", []))
            if not self.a.dry_run:
                self.state["render_segs"] = {**done, **{s: want[s] for s in todo}}
        return (fp(want), outs, act)

    def plan_tracks(self):
        src = [os.path.join(self.frames, s, "tracks.json") for s in self.segs()]
        return (fp(file_fp(*src)), [self.S.o("tracks")], lambda: self.reelcut("tracks", self.frames))

    def plan_overlay(self):
        S = self.S
        tracks = sorted(glob.glob(S.o("tracks", "*.json")))
        n = len(self.tl().get("frames", []))
        outs = [S.o("overlay", f"o_{i + 1:04d}.png") for i in (0, n - 1)] if n else [S.o("overlay")]
        key = fp(file_fp(S.o("timeline.json"), S.o("voice_lines.json"), *tracks), self.sec("overlay"), S.size,
                 file_fp(os.path.join(HERE, "overlay", "overlay.html"), os.path.join(HERE, "overlay", "overlay.mjs")))

        def act():
            if not os.path.isdir(os.path.join(HERE, "overlay", "node_modules")):
                sys.exit(f"overlay: run `npm install` in {os.path.join(HERE, 'overlay')} first")
            if self.state.get("overlay") != key and not self.a.dry_run:      # inputs changed: drop the old layer
                for p in glob.glob(S.o("overlay", "o_*.png")):
                    os.remove(p)
            self.run([self.node, os.path.join(HERE, "overlay", "overlay.mjs"), "--spec", S.path, "--missing", "--jobs", str(self.a.jobs)])
        complete = n and len(glob.glob(S.o("overlay", "o_*.png"))) >= n
        return (key if complete else key + "-incomplete", outs, act)

    def plan_edit(self):
        clips = [self.S.o("graded", s + ".mp4") for s in self.segs()]
        return (fp(file_fp(*clips), self.S.d["segments"], self.sec("edit"), self.S.fps), [self.S.o("film.mp4")],
                lambda: self.reelcut("edit", "--clips", self.S.o("graded"), "--out", self.S.o("film.mp4")))

    def plan_foley(self):
        F = self.sec("sound").get("foley", {})
        on = F.get("enabled") or self.a.with_foley
        args = ["foley", "--spec", self.S.path, "--film", self.S.o("film.mp4")] + (["--force"] if self.a.with_foley else [])
        return (fp(on, F, file_fp(self.S.o("film.mp4")) if on else None), [],
                lambda: self.run([self.py, os.path.join(HERE, "sfx.py"), *args]))

    def plan_sfx(self):
        S = self.S
        if "sound" not in S.d:
            return ("none", [], lambda: print("sfx: no \"sound\" section in the spec"))
        t = self.tl()
        lib = os.environ.get("WORLDKIT_SFX") or S.rel(self.sec("sound").get("library")) or os.path.join(os.path.dirname(HERE), "data", "sfx")
        libf = sorted(glob.glob(os.path.join(lib, "*", "*")))
        return (fp(t.get("starts"), t.get("total"), self.sec("sound"), file_fp(*libf), file_fp(*glob.glob(S.o("foley", "*.wav"))),
                   file_fp(os.path.join(HERE, "sfx.py"), os.path.join(HERE, "sfxgen.py"))),
                [S.o("sfx_stem.wav")], lambda: self.run([self.py, os.path.join(HERE, "sfx.py"), "render", "--spec", S.path]))

    def plan_final(self):
        S = self.S
        out = S.o(S.name + ".mp4")
        video = fp(file_fp(S.o("film.mp4")), self.state.get("overlay"), {k: v for k, v in self.sec("mix").items()
                                                                         if k in ("crf", "preset", "profile")})
        audio = fp(file_fp(S.o("voice_track.wav"), S.o("music_pad.wav"), S.o("sfx_stem.wav")), self.sec("mix"))

        def act():
            prev = S.o(".final_prev.mp4")
            if self.state.get("final_video") == video and os.path.exists(out) and not self.a.dry_run:
                os.replace(out, prev)                  # only the audio changed: keep the encoded picture
                try:
                    self.reelcut("final", "--video-from", prev, "--out", out)
                finally:
                    if os.path.exists(out) and os.path.exists(prev):
                        os.remove(prev)
                    elif os.path.exists(prev):
                        os.replace(prev, out)
            else:
                self.reelcut("final", "--film", S.o("film.mp4"), "--out", out)
            if not self.a.dry_run:
                self.state["final_video"] = video
        return (fp(video, audio), [out], act)

    # ------------------------------------------------------------------ driver
    def forced(self, step):
        f = self.a.force or []
        return "all" in f or step in f or (self.a.from_ and STEPS.index(step) >= STEPS.index(self.a.from_))

    def selected(self):
        sel = [s for s in STEPS if (not self.a.only or s in self.a.only) and s not in (self.a.skip or [])]
        return sel

    def go(self):
        sel = self.selected()
        t00 = time.time()
        for step in STEPS:
            if step not in sel:
                print(f"[{step}] skipped (--only/--skip)")
                continue
            key, outs, act = getattr(self, "plan_" + step)()
            fresh = self.state.get(step) == key and all(os.path.exists(o) for o in outs)
            if fresh and not self.forced(step):
                print(f"[{step}] up to date")
                continue
            if self.a.list:
                print(f"[{step}] would run")
                continue
            print(f"[{step}] running", flush=True)
            t0 = time.time()
            try:
                act()
            except subprocess.CalledProcessError as e:
                json.dump(self.state, open(self.state_path, "w"), indent=1)
                sys.exit(f"[{step}] failed (exit {e.returncode}); fix it and re-run: finished steps are kept")
            if not self.a.dry_run:
                # re-plan after the step: its key then describes the inputs as they are now (outputs it made included)
                self.state[step] = getattr(self, "plan_" + step)()[0]
                json.dump(self.state, open(self.state_path, "w"), indent=1)
            print(f"[{step}] done in {time.time() - t0:.0f}s", flush=True)
        if not self.a.list:
            print(f"pipeline: {time.time() - t00:.0f}s -> {self.S.o(self.S.name + '.mp4')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_root", help="GPU output: <root>/<seg>/frames/f_####.png (layout = spec 'frames')")
    ap.add_argument("--spec", help="reel.json (default: $REEL_SPEC)")
    ap.add_argument("--step", type=int, help="force the frame step of every segment (default: read from each "
                    "segment's frame numbering; 2 = every 2nd frame, RIFE fills in)")
    ap.add_argument("--from", dest="from_", choices=STEPS, help="re-run this step and every later one")
    ap.add_argument("--only", type=lambda s: s.split(","), help=f"comma list of steps ({','.join(STEPS)})")
    ap.add_argument("--skip", type=lambda s: s.split(","), help="comma list of steps to leave out")
    ap.add_argument("--force", type=lambda s: s.split(","), help="comma list of steps to re-run, or 'all'")
    ap.add_argument("--jobs", type=int, default=4, help="parallel browser pages for the overlay")
    ap.add_argument("--with-foley", action="store_true", help="run the AI foley step (GPU machine with MMAudio)")
    ap.add_argument("--list", action="store_true", help="show which steps would run, run nothing")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = ap.parse_args()
    for k in ("only", "skip", "force"):
        bad = [s for s in (getattr(a, k) or []) if s not in STEPS + ["all"]]
        if bad:
            sys.exit(f"--{k}: unknown step(s) {bad} (steps: {', '.join(STEPS)})")
    Pipeline(a).go()


if __name__ == "__main__":
    main()
