# Recording your own face and motion (for any video)

Phone videos of you become reusable units in the asset library (`scripts/capture.py`): one unit per performance,
playable by any character in any later video. The pipeline runs on the laptop CPU, except the optional GPU motion
capture.

## Face (expressions while speaking)
- **What:** you reading the hero lines, about 10–15 s per take. Make one take per character mood if you like (calm, effort, cheering).
- **Framing:** your face fills about a third of the frame, front-facing, camera at eye level, phone on a stand (no hand shake).
- **Light:** soft and even from the front (face a window). No strong backlight and no hard shadow across half the face.
- **Clear face:** no glasses if possible, hair off the forehead, a neutral background.
- **Recording:** 30 or 60 fps, 1080p, no beauty filters. Front camera videos are often mirrored: add `--mirror` if your right eye moves the character's left.
- **Then:** `python3 scripts/capture.py face face_take1.mp4 gang_leader_lines --tags egypt,leader`

## Body motion (hero actions)
One video per action, 5–10 s, each a separate file.

| Action | What to do |
|---|---|
| **Hauling** | Lean forward and pull on an imaginary rope over your shoulder, walking slowly forward, 4–6 pulls |
| **Painting the mark** | Stand at arm's length from a wall and paint broad strokes with a brush, dip it in a pot at your left hip, paint again |
| **Prying** | Push a long imaginary lever down, two hands, knees bent, 3–4 heaves |
| **Cheering** | Arms up, a few jumps, turn to a neighbour |
| **Carrying** (optional) | A sack on your right shoulder, walking across the frame |

- **Camera:** a side view at hip height, 3–4 m away, the **whole body** in the frame the whole time (feet included), phone on a stand and not moving.
- **Clothes:** fitted clothes in a colour that contrasts with the background (no long coat), on a plain floor and wall.
- **Recording:** 30 or 60 fps, 1080p.
- **Then:** `python3 scripts/capture.py motion haul.mp4 haul_lead --tags haul`
  - Add `--gpu` on the GPU machine for world-grounded motion (GVHMR; personal-use only).

## What happens next
- `python3 scripts/capture.py list` shows your captured units.
- A character recipe (`character/gang_leader`) points at them, and the crowd roles (`hero_haul`, `hero_paint`, ...) pick them up.
- Nothing has to be re-recorded for a new video: reuse a unit by name, or record a new take as a new version.
