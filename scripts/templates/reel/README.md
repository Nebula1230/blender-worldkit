# $NAME

A reel made with blender-worldkit (`scripts/new_video.py --template reel`): $N shots, $DUR s at $FPS fps.

| File | What it is |
|---|---|
| `SCENARIO.md` | the story, shot by shot (write it first: science-documentary-scenario skill) |
| `scene.py` | the 3D: one function per shot, CONFIG per shot, hooks (worldkit.shot) |
| `job.json` | what the GPU renders (shots, frames, quality) and what goes in the bundle |
| `reel.json` | the post: voice lines, on-screen text, overlay components, music, transitions |

## 1. Check on the laptop (CPU, builds only, nothing rendered)
```bash
WORLDKIT_ALLOW_CPU=1 blender -b --python $REPO/worldkit/render.py -- build scene.py /tmp/$NAME/A gpu_preview --seg A
```
## 2. Ship to the GPU machine
```bash
python3 $REPO/scripts/make_bundle.py job.json          # -> the tarball named in job.json
```
## 3. Render on the GPU (from the unpacked folder)
```bash
WORLDKIT_OUT_ROOT=/teamspace/studios/this_studio python3 $REPO/scripts/job.py --preview   # stills + REPORT.md
WORLDKIT_OUT_ROOT=/teamspace/studios/this_studio python3 $REPO/scripts/job.py --every 2 --quality gpu_fast
```
## 4. Post on the laptop (after copying out/<name>/final back)
```bash
python3 $REPO/post/pipeline.py reel.json out/$NAME/final
```
