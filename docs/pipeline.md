# Pipeline

## Asset stage: model before the shots

After the scenario and before any shot is built: list the objects the video shows (`ASSETS`), run the asset stage
(`cloud.py launch job.json --assets`: model, deepen, QA, turntable sheet), approve them (`scripts/assets.py approve`),
then shots place approved assets (`worldkit.modeling.place`). Details: `docs/modules.md` "modeling".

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
| Python with kokoro_onnx, soundfile, numpy (+ praat-parselmouth for question intonation) | `$REEL_PYTHON`, spec `tools.python`; `reelcut.py voice` and `music.py` re-run themselves with it when the current Python lacks them |
| Chrome | `$CHROME_PATH`, `$PUPPETEER_EXECUTABLE_PATH`, spec `tools.chrome`, `/usr/bin/google-chrome`, chromium |
| Fonts | spec `overlay.theme.fonts` (`src` file or `fontsource` package), `$REEL_FONTS`, `post/overlay/node_modules/@fontsource` |

`$REEL_SPEC` replaces `--spec`; `$REEL_OUT` replaces the spec's `out_dir` (tests, variants).

### Steps

| Step | Command | Output (in OUT) | Re-runs when |
|---|---|---|---|
| timeline | `reelcut.py timeline` | `timeline.json`: shot starts, voice slots, per-frame shot/local time/text/label | shots, segments, fps, voice gap change |
| voice | `reelcut.py voice` | `voice/line_##.wav`, `voice_lines.json`, `voice_track.wav` | voice lines/slots or `voice` change |
| music | `music.py` | `music_pad.wav`, `music_check.json` (+ `music_stems/` with `--stems`) | shot starts, `music`, `voice_lines.json` or `music_ai/*.wav` change |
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
- **Loop** (`"loop": true` or `{"crossfade": S}`, default 2 s): a reel that loops keeps its audio continuous across the seam. The score (`music.py`, no master fade-out) and the beds that run to `"end"` (`sfx.py`, no fade-out there) render S s past the end; the final mix pads the voice through that tail, then folds it onto the start with an equal-power crossfade and trims to the film's length. The video side wraps by itself (`reelpost.py` reads the render's `scene.json` loop: RIFE in-betweens and the shutter cross the seam).
- **Final**: overlay PNGs scaled onto the film; the voice on top; sound effects and beds side-chain ducked under the voice (`mix.sfx_duck`); music ducked under voice + effects (`mix.duck`); limiter; AAC 192k. Levels: `mix.voice_db`, `sfx_db`, `music_db`, `limit` (0.79 ≈ −2 dBFS keeps the true peak under −1.5 dBTP after AAC), `limit_level: false` (no limiter auto-gain). `reelcut.py mix` writes the same mix to `OUT/mix.wav` for quick level checks.
- **Voice prosody** (`voice`, all optional, unset = plain Kokoro): `ellipsis_pause` (s, a real pause at `...`), `sentence_pause` / `clause_pause` (Kokoro's pauses), `emphasis: {pause, speed}` with per-line `{"emphasis": ["million"]}` as a shot's third `voice` item (a beat before the word and a slower read of it), per-line `{"speed": 0.95}`, `breaths: {gain_db, min_gap, lead, dur}` (soft in-breath before a line when the gap allows). `fill` (0.9: a short line is read slower, down to `min_speed` 0.88, to fill that share of its shot), `max_gap` / `prelap` (a line starts up to `prelap` s before its cut when the silence before it exceeds `max_gap`: J-cuts, a voice that runs on), `warn_gap` (silences reported); `narrator`: a dry documentary-narrator treatment after the TTS (`documentary`, `documentary_deep`, `clean`, or a dict pitch/low/presence/harsh/comp); a phrase is always synthesised in one call (emphasis never splits it); a question followed by more text is its own call (`question_pause`, 0.22 s) and `question_rise` ({semitones 5, dur 0.32}, `false` = off, per line too) bends its end up with Praat PSOLA, since Kokoro ends most questions falling. Reference voices for Chatterbox cloning: `scripts/voice_ref.py search|fetch` (public-domain LibriVox clips -> library `voice/<name>`, F0 measured). `engine`: `kokoro` (default, Apache-2.0) or `chatterbox` (MIT; `pip install chatterbox-tts` in the voice Python, CPU, `reference` optional: a library voice `voice/<name>` stored by `scripts/voice_ref.py fetch` (its reader and licence go to the credits) or a file next to the spec; `exaggeration` 0.5, `cfg_weight` 0.5, `seed`; Chatterbox gives questions their rise itself).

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

##### Maqam music: regional / period scores (`post/maqam.py`, `post/musicinst.py`, `post/musicstyles.py`)

A score need not be chords. Modal layers play melodies in a **maqam** over a drone, on Arabic/Egyptian rhythms:

```jsonc
"music": {
  "style": "ancient_egypt",                         // preset: tempo, maqam, layers, curves, master, sources, ai_bed
  "bpm": 120, "seed": 11,
  "maqam": {"tonic": 62, "name": "hijaz", "changes": [["quarry", "bayati"], ["today", "saba"]]},
  "silences": [["land-0.35", "land+0.02"]],
  "curves": {"ney": [[0, 1], ["end", 0]], "drums": [...]},       // a spec curve replaces the style's curve
  "layers": [                                                     // same "id" = override the style's layer
    {"id": "ney", "type": "ney", "sections": [{"from": "quarry+0.6", "to": "nile.end", "mode": "taqsim", "maqam": "bayati"},
                                              {"from": "white", "to": "today", "mode": "sustain", "maqam": "rast"}]},
    {"id": "oud", "off": true},                                   // remove a style layer
    {"type": "hit", "at": "capstone"}]                            // new layers are appended
}
```

- **Scales** (`maqam.MAQAMAT`, cents above the tonic, so any tuning): rast, bayati, saba, hijaz, nahawand, kurd, ajam, with descending forms (Rast and Nahawand use B flat going down), the ghammaz (second resting degree), and Saba's diminished octave. Degrees are integers. Quarter tones are fractional MIDI (`maqam.midi("bayati", 62, 1)` = 63.5). `maqam` (score-wide, `changes` modulate on the edit) or per layer/section.
- **Rhythms** (`maqam.IQAAT`): maqsum, baladi, saidi, masmoudi (kabir, 8 beats), wahda, malfuf, pulse. Strokes are D (doum), T (tek), k (ka), S (slap). `ornaments` adds ka in empty slots, growing with the layer's curve. Fills: `roll`, `triplet` or `doum_run`.
- **Melody generators**: `taqsim` is an improvisation's arc (low jins first, then rising to the ghammaz and the octave, phrases ending on resting degrees). Every line ends on the tonic (qafla, guaranteed). `sustain` holds long resting notes. `riff` is the oud's ostinato locked to an iqa' (doums on the low tonic, teks walking a motif). `scale` walks the scale up and down (ear test). All are seeded with `random.Random`, pure Python and tested.

| Layer | What | Main keys (defaults in `music.py` `LAYER`) |
|---|---|---|
| `ney` | breathy reed flute. Noise-excited partials, chiff, glides, delayed vibrato. Turns, graces and mordents only in the narration's gaps | `mode` taqsim / sustain / scale, `sections`, `maqam`, `octave`, `lo`/`hi`, `density`, `rest`, `ornaments`, `in_gaps`, `voice_duck`, `timbre` (musicinst `NEY`) |
| `oud` | Karplus-Strong double course (detuned pair) through a wooden-body IR. Risha tremolo | `mode` riff / phrases, `rhythm`, `motif_len`, `change`, `tremolo` (Hz), `tremolo_min`, `ring`, `body` |
| `darbuka` | goblet drum. Membrane modes with a pitch drop, skin noise | `rhythm`, `patterns: [[time, name]]`, `ornaments`, `fills` (`"cuts"`, `"gaps"` = a fill inside each gap of the narration, or times), `fill_beats`, `fill_kind`, `accents`, `sync: "cuts"` (the cycle restarts on each cut), `humanize` |
| `frame_drum` | bendir. Deep doum with snare buzz | as darbuka (default `wahda`) |
| `sistrum` | metal jingles: inharmonic partials, several impacts per shake | `hits: [[beat, level]]` per bar, `accents` (times or `"cuts"`), `rolls: [[from, to]]`, `roll_rate` |
| `drone` + `timbre: "arghul"` | double-reed drone: buzzy wavetable with formants, two beating pipes, circular breathing | `rel: [[semitones from the tonic, weight]]`, `reed` |
| `bed` | an audio file under the score, e.g. the AI bed (below) | `file` (`{out}` = OUT), `at`, `fade_in`/`fade_out`. The licence comes from `<file>.json`. A non-commercial file plays only with `WORLDKIT_ALLOW_NONCOMMERCIAL=1` |
| `strings` | string section on the modal chords: warm band-limited saws, 5 detuned players with their own vibrato, chords crossfaded | `octave`, `bass` (root an octave below), `voices`, `detune`, `attack`, `release`, `xfade`; chords from `harmony` (or `chords` / `bars` / `changes` on the layer) |
| `choir` | soft choir "aah": glottal source through vowel formants, 6 singers, breath | as strings + `vowel` a / o / u / e / i |
| `harp` | arpeggios on the modal chords (Karplus-Strong, plucked mid-string, long ring). Under the voice every other note is dropped | `pattern` (chord-tone indices, continuing up an octave per chord length), `step` (beats), `ring`, `accent`, `thin_under_voice`, `sections` |
| `duduk` | double-reed lead. Same phrase engine as the ney (taqsim / sustain / scale, sections). The reed buzz grows with the breath; long glides, wide delayed vibrato | as ney |
| `taiko` | cinematic low drum: huge doum, soft don (k), rim click (T) | as darbuka; rhythms `epic`, `epic_half`, `heartbeat` (or any iqa') |

- **Narration-aware** (from `OUT/voice_lines.json`: each line's real phrase times):
  - `voice_duck` (0–1) lowers a layer while the voice speaks, before the mix's side-chain duck.
  - Ornaments and drum fills (`fills: "gaps"`) go into the gaps. A fill on a cut that falls under the voice shrinks to a two-note pickup.
  - The pipeline re-runs `music` when the voice lines change.
- **Recordings (CC0) or synthesis**: `"samples": {"sound": "<library name>"}` on a ney / oud / darbuka / frame_drum / sistrum layer uses the sound library's recordings when they exist:
  - Drum hits are sorted into doum / tek / ka by spectral centroid (or `"map": {"D": regex, ...}`).
  - Melodic notes are re-pitched from the nearest recording. The root comes from the file name, else `root`, else the measured pitch.
  - Otherwise the layer synthesises and prints why. The build never depends on a download.
  - The style's `sources` (VCSL darbuka / frame drum on GitHub; Freesound CC0 `ney flute` / `oud single note`, which need the Freesound key) are fetched by `sfx.py fetch` together with `sound.sources`.
- **Credits**: every synthesised instrument, CC0 recording and bed is listed in `credits_music.json` → `SOUND_CREDITS.md`.
- **Styles** (`musicstyles.STYLES`, data only). A new period is a new entry.
  - `ancient_egypt`: arghul drone, ney taqsim, oud riff, darbuka maqsum (VCSL CC0 strokes), frame drum wahda, sistrum, master low-pass 9 kHz, `ai_bed` prompt.
  - `ancient_egypt_epic` (cinematic fantasy-Egyptian):
    - 76 BPM, Hijaz (Phrygian-dominant);
    - `harmony` I – bII – I – bvii in maqam degrees (`[[0,2,4],[1,3,5],[0,2,4],[6,8,10]]`, two bars each);
    - strings, choir "aah", harp, duduk lead, taiko `epic_half`, frame drum, a soft arghul drone;
    - a procedural warm hall (`reverb.hall`);
    - an `ai_bed` prompt describing that style.
- **Modal harmony** (`harmony`): `{"chords": [[degrees]...], "bars": 2, "changes": [[time, [[degrees]...]]]}`.
  - Degrees are taken in the maqam playing at that moment, so one chord list works in any maqam.
  - A change restarts its list, which is cycled every `bars` bars.
  - Used by strings, choir and harp.
- **`beat_scale`** on a drum or oud layer plays its rhythm faster or slower than the score: 0.625 at 76 BPM ≈ 122 BPM. A slow, majestic score can keep a driving middle section.
- **Variants**: `"music_alternatives": {"epic": {...}}` in the spec, rendered with `music.py --variant epic`.
  - Outputs: `OUT/music_pad_epic.wav`, `music_stems_epic/`, `music_pad_epic.check.json`, `music_pad_epic.credits.json`.
  - The reel's own `music`, credits and check stay untouched. To adopt a variant, copy it into `music`.
  - `musicgen.py --variant epic` makes its AI bed (`OUT/music_ai/bed_epic.wav`).
- **Master**:
  - `reverb: {"hall": {"rt60": 2.4, "predelay": 0.025, "low": 1.15, "damp": 0.45}, "wet": 0.3}` builds a warm concert-hall impulse response procedurally (`musicinst.hall_ir`): early reflections, then a stereo tail where the lows ring longer than the highs. Use it instead of a recorded `ir`.
  - Curve keys must move forward in time. A key that goes back (e.g. a `.say` time crossing a shot start after the voice changed) stops the render with the curve's name.
  - Two-pass loudnorm (`master.two_pass`, default on). Single-pass dynamic mode missed the −24 LUFS target by 1–2 LU on a 72 s score.
  - `silences` are also gated after the reverb (per sample, before loudnorm), so a pre-line silence stays silent instead of carrying the reverb tail.
  - Both change the output of older specs slightly. Their layers themselves stay bit-identical (`tests/fixtures/music_legacy.json`).
- **Commands**:
  - `music.py --stems` writes each layer alone to `OUT/music_stems/`. `--library` saves them as `music_layer/<reel>_<layer>` units.
  - `music.py demos [--library] [--only a,b]` → `OUT/music_demos/`: scales of every maqam, ney taqsim / sustain, oud riff / tremolo, darbuka rhythms (synthesised and recorded), frame drum, sistrum, arghul, duduk, harp, strings, choir, taiko, and both style ensembles. Library adds are skipped when the bytes are unchanged. `--library` adds `music_layer/demo_*` units and synthesised one-shots as `sound/*_synth` units.
- **Check** (printed after every render, `OUT/music_check.json`; `music.py check` alone):
  - integrated loudness against the target, true and sample peak, duration against the timeline;
  - RMS inside each silence (must be < −50 dBFS);
  - dry music level under the voice against its gaps, and how many busy events (fills, ornaments) fall in the gaps.

**AI bed** (`post/musicgen.py`, GPU, **non-commercial projects only**):
- What it does: generates a texture from `music.ai_bed.prompt` over the reel's length. Stable Audio Open 1.0 generates up to 47 s per chunk and MusicGen 30 s; the chunks are crossfaded. Output: `OUT/music_ai/bed.wav` + a licence sidecar.
- How it is used: a `bed` layer mixes it under the structural layers.
- Licence switch: without `WORLDKIT_ALLOW_NONCOMMERCIAL=1` it exits before loading a model.
- Setup: `scripts/gpu_cloud_setup.sh --with-musicgen` installs both backends. Stable Audio Open is gated on Hugging Face: accept its licence and set `HF_TOKEN`.
- `musicgen.py plan` shows the chunking.
- `musicgen.py task --task-spec ../reel.json` prints the `job.py` `gpu_tasks` entry, so the bed is made in idle GPU windows while shots render:
  `{"id": "music_ai_bed", "cmd": "WORLDKIT_ALLOW_NONCOMMERCIAL=1 python3 \"${WORLDKIT_REPO:-…}\"/post/musicgen.py --spec ../reel.json --backend stable-audio", "vram_gb": 10, "priority": 2, "env": {"WORLDKIT_ALLOW_NONCOMMERCIAL": "1"}}`.
- Then re-run `pipeline.py --only music,final`.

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
- **Immersion** (2026-12-08, the loop room: "no detail sound at all", "we need to be immersed in each room"): `sound.spaces` gives each room its acoustics (`{"crypt": {"times": [["moon", "moon.end"]], "rt60": 3.2, "predelay": 0.03, "low": 1.2, "damp": 0.4, "wet": 0.4}}`; a cue plays in the space its start falls in, or `"space": "<name>"` / `"none"`). Per cue: `lowpass` / `highpass` (Hz: distance, a wall, no sub rumble on paper or birds), `reverse` (a clock running backwards, debris flying back together), `slice: [min_s, max_s]` (each event a random window of one long take), `pan: {"from", "to"}` (moves across the sound); beds `wide: true` (left and right from different parts of the recording). A source `"use": "<folder>"` reads another sound's files with its own `trim`/`files`. Recipe per room: a wide recorded bed, one or two texture layers (filtered for distance), the events you see, all in the room's space; level each room's stem to about −23 LUFS under music at −14.5 (`sfx.py check` then times every event with the click test).
- **Scored from the picture** (2026-12-08, the loop room: "the rain sound is not good, the shattered statue has no sound"): the burst played 2.4 s after it on screen because cues were timed from the shot table, and the camera of a continuous shot sees each room from the middle of the shot before. Measure the picture (a 4 fps contact sheet per room, per-frame motion and brightness for bursts and flashes, the scene's own geometry for passes and locks), write the moments as top-level `marks` (`{"burst": 23.8}`), hang every cue on one (`"burst+0.1"`), and let the beds and spaces follow what is on screen. For detail, layer per surface: a recorded wash plus `sfxgen` physical models (`drops` on `stone` / `puddle` / `metal` / `wood` with the object's pan moving as the camera passes it; `fracture` into `shatter` for a break, `whoosh` for pieces past the lens, `hum_pass` for lights passing, `arc` for a flash). A bed's `gain_end_db` swells it (rain heard through a doorway, machines building to their crest). A hiss reads as "pure noise": check a rain bed's 10 ms level spread (a recording at 1.6 dB was rejected; drop layers measure 8–70 dB). Impulse layers keep an 18 dB crest (`sfxgen.soft_limit`) so a few clicks cannot clip the stem.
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

## Preflight: GO / NO-GO before spending GPU time

One command checks that a video is correctly configured before it goes to the GPU, and writes a report:

```bash
python3 scripts/preflight.py path/to/job.json [--spec reel.json] [--target laptop|gpu] [--build [A,B]] \
                             [--out PREFLIGHT.md] [--tests] [--hw L4|A100-80|profile.json] [--use personal|commercial]
```

Exit code 0 = **GO** (no FAIL), 1 = **NO-GO**. `PREFLIGHT.md` + `preflight.json` go to `<job out>/` (`--out` elsewhere); every check is a row with PASS / WARN / FAIL / SKIP, the reason and the fix, blockers listed first. Pure Python, no numpy; Blender runs only for `--build` and the target's Blender/GPU checks. The reel spec defaults to `reel.json` next to the job or in its parent folder.

| Section | What it checks (through the engine's own schemas and validators) |
|---|---|
| engine | `--tests`: the pytest suite passes (~90 s; skipped otherwise) |
| job | manifest keys, shots (id, scene exists and defines `build`, args, `frames` "A-B"), quality presets in `worldkit/finish.py` `PRESETS`, `vram_gb` / `weight` sane and consistent, every/jobs values; **frames vs timing**: each shot's frames = `round(t0·fps)`–`round(t1·fps)−1` of its span, from the scene's `SPANS` (read by AST, `SPANS = ST.SPANS` followed into the module, never imported), else a compiled `video.resolved.json`, else the reel's segments (off by 1–2 frames = WARN); scene `SPANS` vs reel segments; `after` placeholders (`{out}`, `{repo}` only); `gpu_tasks` and `queue.d/` (cmd, scripts exist, `after` ids, `{repo}` only where `job.py` fills it); `results`; the `bundle` section (patterns match, folders exist) |
| plan | `scripts/gpuplan.py` plan for the target machine (`--hw`; default the L4 profile, or this machine's GPUs with `--target gpu`): a shot that does not fit one render per card FAILS, unknown memory WARNS; gpu_tasks that never fit a card |
| reel | top-level sections vs `worldkit/spec/validate.py` `POST_KEYS`; overlay / sound / music fragments through `validate._post` (unknown component or layer type = FAIL, open-schema parameter mismatches = WARN); shots ↔ segments ↔ job shots (a segment no job shot renders = FAIL); **voice lines**: words per second of each line's slot (`reelcut.py` slots: next line − `gap`), WARN above 2.8, FAIL when even a fast narrator (3.5 words/s at speed 1.0, plus `ellipsis_pause`s) at the voice's max speed overflows the slot; the last voice run's real durations are shown when `out_dir` has them; voice engine, `narrator` preset, top-level `narrator`/`voice` mappings; `music` by `post/music.py`'s own schema (style, layer types and keys, curves, every time expression, chords, maqam and rhythm names, sample sounds have files or a generator, beds, reverb IR); sound cues (times, sources); `realism` by `post/realism.py validate()`, its shots are job shots, its model vs the card; `continuity` sequences / reference are job shots, classes exist (`worldkit/passes.py`), class pass on; overlay `src` files, `show.shots`, show times, fonts and `post/overlay/node_modules` |
| video | `video.yaml` (job `source`, or next to the job / spec): `scripts/video.py check` |
| bundle | `scripts/make_bundle.py` file list vs what the shots reference: the manifest, the scene modules and their import closure (sys.path folders the modules add, re-scanned until stable), data files and folders their code names (`os.path.join` / literal paths over module constants), versioned caches (`agents_v7.blend`: the version a `VERSION` constant names, else the newest; an older one shipped = FAIL, none = WARN, rebuilt on the GPU), gpu_task inputs, a chatterbox reference voice; imports under an `if` or `try/except ImportError` (and their data) only WARN; licences of what ships (`info.json` / `<file>.json` sidecars, `worldkit/registry.py` `licence_class`) vs `assets.use` (non-commercial or unknown under commercial = FAIL, CC-BY = WARN for the credit line), licensed-looking files (`external/`, `mixamo/`, `.fbx`) need `bundle.private` |
| tools | Blender found and 4.5 LTS; Cycles OPTIX/CUDA device (`--target gpu`); ffmpeg; Kokoro model files + the voice in `voices-v1.0.bin`, the voice Python's modules, chatterbox reference (file or library unit); the tool envs the job needs (gpu_task scripts → gen3d / unirig / gvhmr / kimodo / mediapipe, realism → ComfyUI + Wan weights, `sound.foley` → MMAudio): a **parked** env FAILS with `bash scripts/studio_files.sh unpark NAME` (laptop target: SKIP, they live on the GPU machine); disk for final + preview frames (preset resolution × frames, +60 % with `WORLDKIT_PASSES=1`) and for the bundle |
| build | `--build [A,B]` (all shots by default): headless CPU build (`scripts/blender_slot.sh` on the laptop, directly with `--target gpu`) into `<job out>/preflight/<shot>/`, then `sceneqa.json` (+ `worldqa.json` / `peopleqa.json`): `missing_image`, `camera_inside`, `floating`, `sunk`, `buried`, `subject_cut` are blockers (`WORLDKIT_PREFLIGHT_BLOCKERS=a,b` overrides), the rest WARN; lookdev "not evaluable" materials; share of objects classed `other` (> 20 % WARN, > 50 % FAIL); `fingerprint.json` vs `<job dir>/baseline/<shot>.json` (`WORLDKIT_PREFLIGHT_BASELINE`); the build's VRAM estimate (× 1.15) vs the card budget and vs the shot's label |

`assets.use` comes from `--use`, else reel `assets.use`, else `video.resolved.json`, else `personal` when the job sets `WORLDKIT_ALLOW_NONCOMMERCIAL=1` (env or a gpu_task), else commercial. Run it on the laptop before `make_bundle.py`, then on the GPU machine with `--target gpu` before `job.py`.
