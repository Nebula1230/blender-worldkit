# Vision: a studio for short explainer reels, written in code

## What this is for
blender-worldkit turns an idea into a **finished, studio-looking 60–100 s vertical video** (Reels, TikTok, Shorts) about science, engineering, history or space, with one person and an AI pair-programmer instead of a studio crew.

The pyramid reel was the first production through it. It is not the template for every video; every capability it needed now lives here, generic, so the next video in any setting starts from everything already built.

What one video should be able to show, whatever its topic:

| Topic | Example of what the toolkit should handle |
|---|---|
| History | How a medieval cathedral was raised; a Roman harbour at work; the voyage of one spice sack |
| Engineering | Inside a turbine; how a suspension bridge carries a truck; one rivet through a shipyard |
| Science | The path of one water molecule through a tree; a cell dividing; a neutrino crossing the Earth |
| Space | The Voyager journey; a black hole's light paths; building a lunar base |
| Places today | A busy port; a dam; a construction site; a city's water network |

## The quality bar
A finished video is judged with one **studio rubric**, scored /10 per area. The reference is a TV or streaming documentary reconstruction, watched on a phone.

| Area | What "10" looks like |
|---|---|
| Idea and story | One surprising truth, felt; a human or an object to follow; hook, loops and payoff shown, not told |
| Camera | Motivated moves with operator feel, framing that guides the eye, transitions inside the camera |
| World | Real terrain, real skies, believable materials, density and life at every scale, correct period or place |
| People and motion | Varied people, motion that fits each task, hands and feet in contact, no twins, no sliding |
| Light | Each shot lit with intent: key, fill and rim on what matters, atmosphere that gives depth |
| Grade and text | Shots that match, one look, readable designed text inside the platform's safe zones |
| Sound | Narration that breathes; effects for every action; ambience beds; music that follows the story |
| Truth | Every claim sourced; anything reconstructed or illustrative labelled on screen |
| Production | One command per stage; reproducible; GPU fully used; fast look passes |

**Target:** 8/10 or more for every video. The pyramid reel's audit (2026-12-01: about 6/10 against a studio, 8/10 as a Reel) is the first benchmark. Its gaps define the roadmap below.

## How a video is made (the same for every topic)
1. **Scenario first** (science-documentary-scenario skill): the idea, the hook, the shot table, sources, honesty labels, a scorecard. Nothing is built until it's approved.
2. **Scaffold:** `scripts/new_video.py <name> --template reel` creates a project with:
   - `SCENARIO.md`
   - `scene.py` (one function per shot, plus a `CONFIG` table)
   - `job.json` (render and bundle)
   - `reel.json` (voice, text, sound, music, edit)
3. **Build the world** from engine modules and a setting kit; the project writes only its content.
4. **Check on the laptop** with CPU builds only: numbers, framing checks and fingerprints. Nothing is rendered there.
5. **Render on a rented GPU:**
   - a 10-minute look pass, then a preview, then the final
   - one bundle and one command
   - the next shot builds while the GPU renders the current one
6. **Finish on the laptop:**
   - shot matching and grade
   - frame interpolation
   - overlay
   - narration, effects, ambience and music mixed to platform loudness
7. **Audit with the rubric,** fix the weakest area, then publish with sources in the pinned comment.

## The architecture: three layers, one rule
```
engine (this repo, public)      techniques any video can use: shot runner, camera, hero + decal + tracks,
                                sky, atmosphere, terrain (any place on Earth), water, vegetation, placement,
                                crowds, assets (CC0 + AI 3D), render pipeline, post (grade, cut, overlay,
                                sound, music), regression fingerprints
kits (worldkit/kits/<setting>)  a period or place, made once and reused: egypt_ok today; next: medieval town,
                                Roman port, modern city, factory, space hardware, microscopic world
projects (private folders)      content only: the shots, the layout, CONFIG, reel.json, licensed files
```

**The rule:** if code would need a project's name in it, it belongs one layer up, with parameters. A new setting means a new kit, never a fork of the engine. This is enforced by the `reel-toolkit` skill and by fingerprints: a change to the engine must leave every existing project's scenes identical, or explain why not.

## Principles
- **Real data first:** elevation data, photographed skies, scanned materials, motion capture, museum photos. Procedural generation fills the gaps; AI 3D models are a first-class source for hero objects and variety, always labelled.
- **Story drives the shot, and the shot drives the tech.** A capability is added because a shot needs it, then generalised for the next video.
- **The GPU only renders.** All CPU work (simulation, baking, tessellation, layout) happens once at build time, so a rented GPU is never idle.
- **Cheap to iterate:** numbers before stills, stills before long renders, look passes before previews.
- **Honest by construction:** sources in the scenario, reconstruction labels in the overlay, credits files for every asset and sound.
- **Free and open:** CC0 and public-domain assets, open models with permissive licences, no paid lock-in; licensed files stay private.

## Capability roadmap (from the first audit's gaps; each item is generic)
| Capability | Today | Next step | Status |
|---|---|---|---|
| Sound | narration (TTS), synthesised score | sound-effect cues and ambience from CC0 libraries, optional AI foley, ducked mix to platform loudness, prosody controls, CC0 instrument stems | in progress |
| Camera feel | hand-keyed paths (PCHIP), handheld noise | damped follow of a hero or track, ease and settle, lens breathing, automatic framing checks against safe zones | in progress |
| Look loop | multi-hour GPU previews | 10-minute look pass, automatic still checks (exposure, horizon, hero size, empty frames) | in progress |
| People | varied bodies, baked cloth sway, roles with tools | a pinned cast (one character across shots), two-hand contact, foot locking, head reactions, licensed hero clips, then women, children and modern costumes as kits | planned |
| Light | real sky + sun | light cards (rim, fill, kicker) per shot, hero-shot quality overrides | planned |
| Story payoffs | told in narration | shown on screen: reusable "where it is now" inserts through kits | planned |
| Text design | functional overlay | eased motion, type scale, brand themes, platform safe zones | planned |
| Settings | Ancient Egypt | more kits as videos need them (medieval, Roman, modern industry, space) | per video |
| Asset library | generated and captured assets stay in each project's folders | one shared, growing library of characters, creatures, props, motions and faces, each with tags, a thumbnail, its source (prompt, image, capture) and its licence class; `video.py assets search`, then use by name in any `video.yaml`; bundles carry only what a video uses; synced to persistent storage (rclone: a Hugging Face private dataset or Cloudflare R2) so GPU jobs pull it at start and push new assets at the end. Every video leaves its guardians, boats and animals for the next | planned (user-approved 2026-12-01) |
| Proof of generality | one production | a second, short video in a different setting, built only from engine + kit | after the pyramid |

## What it is not
- **Not a game engine or a real-time tool:** quality comes from offline path tracing.
- **Not an AI video generator:** the world is built and lit in 3D; AI is used for assets (3D models), voice and optionally sound, and labelled.
- **Not tied to one topic, one place or one platform:** 9:16 is the default, not a limit.

## Measuring progress
For every video, record:
- the rubric score per area
- GPU hours per finished second
- laptop build time
- the number of new engine capabilities vs project-only lines

The goal is that each video scores higher and costs less than the last, because the previous one left its tools behind.
