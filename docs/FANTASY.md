# Fantasy videos: what the engine needs (generic)

The same rule as everywhere: an engine module or a setting kit, never project code. A fantasy video is a
`video.yaml` with a fantasy kit (palette, materials, architecture pieces, creatures, effects) and its shots.
This document lists what such videos need, what already exists, and the order to build the rest.

## What carries over unchanged
Spec + plug-ins (`video.yaml`, registry), shot runner and sequence light continuity (`shot.run`, `cfg["light"]`),
palette calibration (`lookdev`), camera (`path`, `follow`, framing checks), atmosphere (aerial perspective, shafts,
mist), water, terrain + DEM, scatter/biome, crowds (agents, crowdsim, behaviours, locomotion, life layers), AI 3D
(TRELLIS + UniRig), text-to-motion, captures (face, body), asset library, GPU planner, results archive, post kit
(grade, continuity matching, sound, music, voice, AI realism pass).

## What fantasy adds

### 1. Worlds that cannot exist
| Need | Generic capability | Module |
|---|---|---|
| Floating islands, arches, spires, colossal cliffs, crystal fields | SDF / volume landforms meshed at build time (union, smooth blend, noise displacement, erosion-like masks), with dangling roots and falls into the void | `terrain` (+ `terrain.sdf`) |
| Skies of other worlds | a sky composer: HDRI or physical sky + layers (planets, moons, rings, nebula, aurora, stars, eclipse, two suns with two shadows) | `sky.compose` |
| Strange air | tinted aerial perspective, floating motes (pollen, embers, spores), luminous fog, underwater caustics and murk | `atmosphere` presets + `volumes` |
| Impossible water and fluids | waterfalls into clouds, lava (emissive core + cooling crust), glowing liquids, frozen falls, giant ocean swells (baked) | `water` (+ `water.lava`, `water.fall`) |
| Alien and magical vegetation | grammar plants (L-systems with parameters), giant mushrooms, bioluminescent species (emission driven by masks, pulsing) | `biome` (+ `biome.grammar`) |
| Architecture at any scale | modular pieces (wall, arch, tower, bridge, stair, dome) assembled by a shape grammar; ruin and overgrowth passes; a scale ladder (hut to colossus) | `architecture` (new) |

### 2. Characters and creatures
| Need | Generic capability | Module |
|---|---|---|
| Humanoid races (elves, giants, dwarves, orcs) | MPFB proportion presets + bone scaling + skin/ear/horn add-ons; costumes (armour, robes, cloaks with baked cloth) | `characters`, costume plug-ins |
| Creatures of any body plan | skeleton templates (biped, quadruped, bird/dragon, serpent, insect 6/8 legs, tentacled), AI 3D bodies auto-rigged onto them | `characters`, `gen3d`, `autorig` |
| Creature motion | procedural gait library per body plan (walk/trot/gallop, flap/glide/bank, slither, hover, crawl), foot IK per leg on any ground, tail/wing/tentacle secondary motion (spring chains, baked) | `locomotion` (N legs), `creatures` (new) |
| Flocks, swarms, armies | 3-D steering (boids, flight lanes, formations) with the same no-twins and QA as crowds | `crowdsim` (3-D) |
| Faces | ARKit units on stylised faces; captures retargeted to non-human faces (unit mapping tables) | `characters.face_*` |

### 3. Magic and visual effects (the heart of the genre)
A `vfx` module of composable primitives, each a library unit, triggered on a timeline:
`vfx.spell(caster, kind="bolt", t0=3.2, duration=1.1, colour="#7fd4ff")`.
- **Light:** beams, bolts, lightning (branching curves), glows, flashes with light emission that lights the set.
- **Particles:** sparks, embers, motes, dust trails, magic sand; ribbons and trails following hands or objects.
- **Shapes:** spell circles and runes (the decal stroke-reveal of `decal` already draws them), shockwaves (expanding rings + displacement), shields (fresnel spheres), portals (refractive volume + rim emission).
- **Transformations:** dissolve / reveal shaders driven by noise masks, morphs between shapes, petrification and growth.
- **Simulations:** fire, smoke, explosions, water splashes (Mantaflow), baked on the GPU machine as side tasks; the caches (VDB) are library units.

### 4. Camera language
Scale reveals (push-in plus dolly-zoom), flythroughs around colossal structures, creature POV and chase cams, crane
moves over armies; scale cues automatically placed (people, birds, haze) so the size reads.

### 5. Look
Per-world palettes (`lookdev`), light moods beyond the real sky (teal-orange, violet dusk, bioluminescent night,
two-sun noon), stylisation options (painterly grade, toon/NPR line art with Grease Pencil), AI realism pass with
fantasy prompts and style references.

### 6. Sound
Magic and creature sound design (synthesised whooshes, impacts, AI foley), creature voices (pitch/formant
transforms of recorded or TTS voices), ethereal and orchestral music stems.

## Order to build (each step usable on its own)
1. **Fantasy kit template** (`kits/fantasy_base`): palette, materials (crystal, glowing stone, alien rock, metal,
   enchanted wood), a first set of architecture pieces, light moods. Proves the kit pattern outside history.
2. **`sky.compose`** and **`vfx` primitives** (light, particles, shapes, dissolves): the biggest visual leap.
3. **SDF landforms** (floating islands, arches, spires) and **lava / falls**.
4. **Creatures**: skeleton templates, procedural gaits with N-leg foot IK, wings and tails, flying crowds.
5. **Architecture grammar** and ruin/overgrowth.
6. **Simulation bakes** on the GPU side-queue (fire, smoke, splashes) as library units.
7. **Stylisation** (NPR, painterly) and the fantasy sound kit.

A demo drives each step: e.g. a 60 s reel "the floating city at dusk" (islands, falls, a flying creature, a spell
lighting the city), scored with the VISION rubric like every other video.
