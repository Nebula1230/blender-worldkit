# Pipeline

## Post-production: the reel spec and the post kit

After the GPU frames come back, one command makes the finished reel:

```bash
python3 post/pipeline.py GPU_OUT --spec path/to/reel.json [--step 2] [--jobs 4]
```

`GPU_OUT/<seg>/frames/f_####.png` (layout = spec `frames`) and optional `GPU_OUT/<seg>/tracks.json` (screen tracks from the build). Everything else comes from `reel.json`; the kit has no shot ids in its code.

### Install (once)

```bash
cd post/overlay && npm install    # puppeteer-core 23.11.1 + @fontsource/inter 5.1.0, pinned; Chrome is not downloaded
```

| Tool | Looked up in (first found) |
|---|---|
| ffmpeg | `$WORLDKIT_FFMPEG`, spec `tools.ffmpeg`, `ffmpeg/ffmpeg` under `$WORLDKIT_TOOLS` / spec `tools.dir` / `<engine>/tools` / `post/`, `PATH` |
| RIFE (`--step 2`) | `rife/` in the same tool folders (via `reelpost.py`; the pipeline passes `WORLDKIT_TOOLS`/`WORLDKIT_FFMPEG`) |
| Kokoro models | `$REEL_VOICES`, spec `tools.voices`, `voices/` in the tool folders (`kokoro-v1.0.onnx`, `voices-v1.0.bin`) |
| Python with kokoro_onnx, soundfile, numpy | `$REEL_PYTHON`, spec `tools.python`; `reelcut.py voice` and `music.py` re-run themselves with it when the current Python lacks them |
| Chrome | `$CHROME_PATH`, `$PUPPETEER_EXECUTABLE_PATH`, spec `tools.chrome`, `/usr/bin/google-chrome`, chromium |
| Fonts | spec `overlay.theme.fonts` (`src` file or `fontsource` package), `$REEL_FONTS`, `post/overlay/node_modules/@fontsource` |

`$REEL_SPEC` replaces `--spec`; `$REEL_OUT` replaces the spec's `out_dir` (tests, variants).

### Steps

| Step | Command | Output (in OUT) | Re-runs when |
|---|---|---|---|
| timeline | `reelcut.py timeline` | `timeline.json`: shot starts, voice slots, per-frame shot/local time/text/label | shots, segments, fps, voice gap change |
| voice | `reelcut.py voice` | `voice/line_##.wav`, `voice_lines.json`, `voice_track.wav` | voice lines/slots or `voice` change |
| music | `music.py` | `music_pad.wav` | shot starts or `music` change |
| measure | `reelpost.py measure` | `grade.json` | only when missing (it keeps hand edits); `--force measure` |
| render | `reelpost.py render --step N --size W×H` | `graded/<seg>.mp4` | per segment: its frames, `grade.json`, step, size |
| tracks | `reelcut.py tracks GPU_OUT` | `tracks/<seg>.json` | any `tracks.json` changes |
| overlay | `node post/overlay/overlay.mjs --missing` | `overlay/o_####.png` | timeline, voice lines, tracks, `overlay`, kit files change; resumes a partial layer |
| edit | `reelcut.py edit --clips OUT/graded` | `film.mp4` | clips, `segments`, `edit` change |
| foley | `sfx.py foley` (AI, **off by default**; `--with-foley` or `sound.foley.enabled`) | `foley/*.wav` | film or `sound.foley` change; skips cleanly without MMAudio |
| sfx | `sfx.py render` | `sfx_stem.wav`, `sfx_cues.json`, `SOUND_CREDITS.md` | shot starts, `sound`, library files, foley beds change |
| final | `reelcut.py final` | `<name>.mp4` | film, overlay, voice, music, sfx, `mix` change; audio-only changes copy the video stream (`--video-from`) |

State lives in `OUT/pipeline.json` (input fingerprints). `--list` shows what would run, `--dry-run` prints the commands, `--only a,b` / `--skip a,b` select steps, `--force a,b|all` re-runs, `--from STEP` re-runs that step and all later ones. Every step can also be run alone with the commands above.

### Spec (`reel.json`)

All paths are relative to the spec file. Times on the reel clock are **time expressions**: seconds, `"nile"` (shot start), `"nile.end"`, `"land-0.35"`, `"land+0.02+0.05"` (offsets chain left to right), `"end-2.5"`.

```jsonc
{
  "name": "pyramid_gpu", "fps": 30, "size": [1080, 1920], "out_dir": "out_reel",
  "frames": "{seg}/frames/f_*.png",
  "tools": {"dir": "../tools/post", "voices": "../tools/voices", "python": "../tools/piper-venv/bin/python"},
  "segments": [{"seg": "A", "span": [0, 4], "out": {"type": "cut"}},              // render segments and how each one ends
               {"seg": "G", "span": [51, 55.3], "out": {"type": "flash", "dur": 0.6}}, ...],
  "shots": [{"id": "nile", "seg": "B", "dur": 8, "voice": [0.15, "In 2013, ..."],  // voice: [offset in shot, text]
             "text": "THE DIARY OF MERER · ...", "label": "Tallet 2013 · ..."}, ...],
  "voice": {"voice": "bm_george", "lang": "en-gb", "speed": [1.0, 1.2, 0.04], "gap": 0.12,
            "reverb": {"ir": "...wav", "wet": 0.2}, "loudness": {"I": -14, "TP": -1.5, "LRA": 9}},
  "grade": {"step": 2, "measure": [], "render": []},          // extra reelpost.py arguments
  "edit": {"crf": 15, "preset": "slow", "transitions": {"whip": "hblur"}, "exact": true},
  "mix": {"duck": {"threshold": 0.05, "ratio": 3, "attack": 120, "release": 800}, "limit": 0.89, "crf": 17},
  "music": {...},                                             // below
  "overlay": {"theme": {...}, "components": [...]}            // below
}
```

- **Timeline**: shots play back to back; a voice line's slot ends `gap` s before the next line (the last one at the end). `voice` speeds a line up by `speed[2]` steps, up to `speed[1]`, only when it overflows its slot.
- **Edit**: transitions `cut`, `whip` (hblur), `flash` (fadewhite), `wipe` (wipeleft), `dissolve` (fade), `fade` (fadeblack), `slide`, `zoom`, or any ffmpeg xfade name added under `edit.transitions`. A transition of `dur` overlaps the next segment, so spans overlap by `dur` (G ends at 55.3, H starts at 54.7). With `exact` (default) every clip is trimmed or held to its span, so the film is exactly the timeline. Outputs are tagged BT.709.
- **Final**: overlay PNGs scaled onto the film; the voice on top; sound effects and beds side-chain ducked under the voice (`mix.sfx_duck`); music ducked under voice + effects (`mix.duck`); limiter; AAC 192k. Levels: `mix.voice_db`, `sfx_db`, `music_db`, `limit` (0.79 ≈ −2 dBFS keeps the true peak under −1.5 dBTP after AAC), `limit_level: false` (no limiter auto-gain). `reelcut.py mix` writes the same mix to `OUT/mix.wav` for quick level checks.
- **Voice prosody** (`voice`, all optional, unset = plain Kokoro): `ellipsis_pause` (s, a real pause at `...`), `sentence_pause` / `clause_pause` (Kokoro's pauses), `emphasis: {pause, speed}` with per-line `{"emphasis": ["million"]}` as a shot's third `voice` item (a beat before the word and a slower read of it), per-line `{"speed": 0.95}`, `breaths: {gain_db, min_gap, lead, dur}` (soft in-breath before a line when the gap allows). `fill` (0.9: a short line is read slower, down to `min_speed` 0.88, to fill that share of its shot), `max_gap` / `prelap` (a line starts up to `prelap` s before its cut when the silence before it exceeds `max_gap`: J-cuts, a voice that runs on), `warn_gap` (silences reported); `narrator`: a dry documentary-narrator treatment after the TTS (`documentary`, `documentary_deep`, `clean`, or a dict pitch/low/presence/harsh/comp); a phrase is always synthesised in one call (emphasis never splits it). Reference voices for Chatterbox cloning: `scripts/voice_ref.py search|fetch` (public-domain LibriVox clips -> library `voice/<name>`, F0 measured). `engine`: `kokoro` (default, Apache-2.0) or `chatterbox` (MIT; `pip install chatterbox-tts` in the voice Python, CPU, `reference` voice file optional).

#### `music`

`seed`, `sr`, `bpm`, `start`, `chord_bars`; `progression`: chords `{name, bass, pad: [MIDI], arp: [MIDI]}`; `ending: {at, chord}`; `curves: {name: [[time, gain], ...]}` (linear); `silences: [[from, to]]` (hard mute, notes skipped); `layers` in order, each `{"type", ...}` with defaults in `music.py` `LAYER`:

| Layer | Main keys |
|---|---|
| pad | `curve`, `level`, `partials`, `detune`, `lfo`, `xfade` (crossfade at chord changes) |
| drone | `curve`, `curve_scale`, `notes: [[midi, weight, phase]]`, `level` |
| arp | `curve`, `pattern` (indices into the chord's arp notes), `step` (beats), `accents`, `pan`, `echoes: [[beats, gain]]`, `until` |
| bass | `curve`, `hits: [[beat, level]]` per bar on the chord root, `harmonics`, `attack`, `decay` |
| ticks | `from`, `to`, `ramp` (time span of the rate ramp), `rate: [start, end]` per second |
| hit | `at`, `notes: [[midi, weight]]`, `decay`, `length` |
| shimmer | `from`, `to`, `fade_in`, `fade_out`, `notes`, `level` |
| riser | `from`, `to`, `level`, `power`, `cutoff` |

`master`: `peak`, `lowpass`, `highpass`, `reverb: {ir, wet}`, `fade_out`, `loudness: {I, TP, LRA}` (default −24 LUFS: it sits under a −14 LUFS voice and is ducked further in `final`).

Recorded CC0 samples join the synthesis as `sample` layers (sounds from the `sound.sources` library, e.g. VCSL):

| mode | Keys |
|---|---|
| `hits` (percussion) | `sound`, `hits: [[beat, level]]` per bar (tempo-synced), `curve`, `level`, `pitch_jitter` (semitones), `gain_jitter`, `spread`, `from`/`to` |
| `notes` (plucked) | `sound`, `notes: arp|pad|bass`, `pattern`, `step` (beats), `octave`; each note re-pitched from the nearest sample (root from the file name, `root_regex`, or `root`) so it is in key |
| `loop` (drones) | `sound`, `octave`; looped per chord and re-pitched to the chord's bass, crossfaded (`xfade`) |

They use their own random stream, so adding one leaves the synthesised layers bit-identical. Their credits go to `SOUND_CREDITS.md`.

#### `sound`

```jsonc
"sound": {
  "seed": 11,
  "sources": {                                     // name -> where it comes from (library folder data/sfx/<name>/)
    "thud":  {"commons": ["File:Dull thud.ogg"], "procedural": "thud"},
    "chisel": {"freesound": {"query": "chisel stone hit", "max": 4}, "procedural": "chisel"},
    "harp":  {"github": {"repo": "sgossner/VCSL", "license": "CC0", "paths": ["Chordophones/.../EWHarp_Normal_C3_v2_RR1.wav"]}}},
  "silences": [["land-0.35", "land+0.45"]],      // beds and repeats muted
  "cues": [
    {"sound": "thud", "at": "land+0.02", "gain_db": -4},                                       // one-shot
    {"sound": "sail", "times": ["nile+1.2", "nile+4.6"], "gain_db": -20, "pitch": [-1, 1]},
    {"sound": "chisel", "every": 0.6, "from": "quarry+0.3", "to": "quarry.end-0.2", "jitter": 0.05,
     "pitch": [-1.5, 1.5], "gain_db": -17, "gain_end_db": -22, "gain_jitter_db": 4, "pan": [0.25, 0.75]},
    {"sound": "river", "bed": true, "from": "nile", "to": "nile.end", "gain_db": -24, "fade_in": 0.5, "fade_out": 0.8}],
  "foley": {"enabled": false, "beds": [{"from": "nile", "to": "nile.end", "prompt": "river water, wooden boat", "gain_db": -22}]}
}
```

- **Sources** resolve in order: files already in the library folder (any provider put them there, or your own), else the procedural generator (`procedural`, default = the sound name; kinds in `sfxgen.py`: thud, creak, rope_creak, splash, wind, water, river, chisel, crowd, cheer, birds, drum, sail_flap, oars, riser, swell, hit, resolve, breath, bustle, pigeons). The build never fails for a missing recording.
- **Providers** (`sfx.py fetch`, network, CC0 / public domain only, licence checked at download): `commons` (Wikimedia Commons titles; no key), `github` (a public repo declared CC0, e.g. the VCSL instrument library), `freesound` (CC0 filter; needs a free key in `~/.config/worldkit/freesound_token`, mode 600, never printed; without it the step prints how to create one and moves on). `sfx.py search commons|freesound "query"` lists candidates. Each file gets a `.json` sidecar (title, author, licence, URL).
- **Cues**: `at` / `times` / `every` + `from`/`to` (with `jitter`), or `bed: true` (looped with crossfades from a random point, `norm: rms`). Per cue: `gain_db` (one-shots are peak-normalised to −1 dBFS first, beds RMS-normalised to −20 dBFS), `gain_end_db` (ramp across repeats), `gain_jitter_db`, `pitch` (semitones, number or `[lo, hi]`), `pan` (0–1 or range), `fade_in`, `fade_out`, `dur`, `mute` (follow `silences`). A random variant is picked per hit, so repeats never sound copied; every cue has its own seeded stream (deterministic).
- **AI foley** (`sound.foley`): `sfx.py foley` cuts each bed's time range from `OUT/film.mp4`, runs `post/foley.py` (MMAudio, GPU) with its prompt, and stores `OUT/foley/bed_##.wav` + `.json`; `sfx.py render` mixes them in and `SOUND_CREDITS.md` lists them as **AI-generated sound**. Off unless `enabled` or `pipeline.py --with-foley`; on the Studio add it to the job's `after` hook, e.g. `"after": "python3 post/pipeline.py {out} --spec reel.json --with-foley --only foley,sfx,final"`.
- **Credits**: `OUT/SOUND_CREDITS.md` gathers sound effects, music samples and the TTS engine (`credits_*.json`).
- **QA**: `sfx.py check OUT/<name>.mp4` measures EBU R128 loudness of the voice stem and the final mix (integrated, LRA, true peak) and counts clipped samples. Cue timing is checked twice: each cue's placement in the stem is verified exactly (stem minus all other cues = that cue), then a click test runs the real mix chain (ducking, limiter, AAC) with every cue replaced by a one-sample click and finds each click within one frame of its time. It also correlates the actual sounds with the final mix (informative: quiet or slow-attack cues under voice and music can't be located). Writes `OUT/sound_check.json`; targets `mix.voice_lufs` (−14) and `mix.true_peak` (−1.5 dBTP).

#### `overlay`

`theme`: `colors` (`ink`, `accent`, `dim`, `accent2`, `warm`), `fonts` (`[{family, weight, fontsource | src}]`, default Inter 400/600/800), `font` (CSS family), `shadow`, `css` (extra CSS). `components` are drawn in list order (later = on top). Every component takes `style` (CSS overrides, numbers in px, e.g. `{"top": 400}`) and `show`:

- `show.shots` (default: every shot) / `show.exclude`: on which shots it appears;
- either `from`/`to` (time expressions, window on the reel clock) or `in`/`out` (window in each shot: `[in, dur - out]`; a number or `{"<shot>": v, "*": default}`);
- `fade` or `fade_in`/`fade_out` (0 = hard edge), `opacity`.

| Component | Keys |
|---|---|
| `hook` | `kicker`, `title` (HTML) |
| `shot_title` | text from each shot's `text` (or `texts: {shot: text}`, `field`); `accent_chars` coloured with `accent` |
| `big_text` | same text sources, large accent type |
| `captions` | phrases of each voice line (split at `. ? ! ; :`), timed by characters over the spoken length from `voice_lines.json`; `lead`, `tail`, `fade` |
| `label` | each shot's `label` (honesty / source line) |
| `counter` | `title`, `keys: [[time, value]]` (reel clock; `local: true` for shot time), `ease`, `format` (locale), `template`, `sub: {template, from, to, round, clamp}` (a second line mapped from the value) |
| `gauge` | `title`, `keys` (shot time by default) with `ease: "smooth"`, `scale`, `states: [{until, html}]` with `{v}` |
| `inset` | `src` (SVG/PNG/JPG/WebP) or `papyrus: {seed, rows, paper, ink, red}` (stylised generator); `reveal: {dir: rtl|ltr|ttb|btt, start, dur}` |
| `ring` | `windows: {seg: [from, to]}`, reads `OUT/tracks/<seg>.json` (`tracks.<name>.frames[<frame>] = [x, y, depth, size, visible]`, normalised x/y, keyed by reel frame); `tracks` (names tried in order), `labels: {shot: text, "*": text}`, `radius_scale`, `radius: [min, max]`, `pulse`, `flip_x`, `fade` |
| `route` | `viewBox`, `path` (SVG d) or `points` (smoothed), `path_style`, `under`/`over` (extra SVG elements `{tag, ...attrs}`), `labels: [[text, x, y]]`, `dot`, `progress: {shot: u | [u0, u1]}` (0–1 along the path, eased over the shot) |
| `end_card` | `title` (HTML), `sub` |

`node post/overlay/overlay.mjs --at 2,8,15` renders only those times (previews); `--range a:b` a frame range; `--jobs N` runs N browsers.

### Verified on the pyramid (GPU edition)

`engineering-reels/pyramid/reel.json` is `shots_gpu.json` plus what `overlay_gpu.html` and `music_build.py` hard-code. Against the pyramid's own scripts: identical `timeline.json` (starts, voice slots, frames, segments), bit-identical voice lines and `voice_track.wav` and bit-identical `music_pad.wav` (same ffmpeg build), and pixel-identical overlay frames at 2, 8, 15, 22, 30, 39, 45, 53, 60, 70 s. Across 309 frames, 270 are identical; the rest differ by 8–227 px around the route map's moving dot. Chrome's antialiasing there depends on which frame was drawn before, and two runs of the original script differ by the same amount.

Sound, on placeholder frames: the full 72 s mix (Kokoro voice with prosody, 12-layer score including 4 CC0 VCSL sample layers, 48 sound events from 22 sources) measured voice −14.0 LUFS (true peak −1.5 dBTP), final mix −14.2 LUFS, LRA 3.2 LU, true peak −2.0 dBTP, no clipped samples. All 37 cue onsets came through the mix chain within 5.0 ms (click test, the AAC offset). With the prosody and sample layers removed, voice and music are still bit-identical to the original scripts.
