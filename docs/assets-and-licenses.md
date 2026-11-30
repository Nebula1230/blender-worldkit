# Assets, tools and licences

Nothing below is committed to this repo; `scripts/setup.sh` downloads it. Versions are the ones tested together (Blender 4.5.17 LTS, 2026-11-30).

## Installed by setup.sh

| What | Version | Licence | Used for |
|---|---|---|---|
| [Blender](https://www.blender.org) | 4.5.17 LTS | GPL-2.0+ | everything |
| [MPFB](https://extensions.blender.org/add-ons/mpfb/) (MakeHuman Plugin for Blender) | 2.0.18 | GPL-3.0 | random humans, `cmu_mb` rig |
| [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks.html) | pack | CC0 | clothes, eyes, hair, proxies |
| MakeHuman skins01 | pack | CC0 | 46 skins |
| [OpenScatter](https://github.com/GitMay3D/OpenScatter) | 1.0.6 (4.5 build) | GPL-3.0 | scatter engine (geometry nodes) |
| [Camera Shakify](https://extensions.blender.org/add-ons/camera-shakify/) | 0.5.1 | GPL (code) + data licence in the package | recorded camera shake |
| [BlenderKit](https://github.com/BlenderKit/blenderkit) (optional, GUI) | 3.21.8 | GPL; assets per BlenderKit licence (free/royalty-free tiers) | 48k+ models/materials, needs login |
| [CMU Graphics Lab Motion Capture](https://mocap.cs.cmu.edu) via the [cgspeed BVH release](https://github.com/una-dinosauria/cmu-mocap) | — | free to use, see CMU terms | 2,500+ motion clips |
| [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) | 20221029, model v4.6 | MIT | frame interpolation |
| [ffmpeg static](https://johnvansickle.com/ffmpeg/) | 7.0.x | GPL-3.0 | upscale, grade, encode |

## Downloaded on demand

| What | Licence | Notes |
|---|---|---|
| [Poly Haven](https://polyhaven.com) models, HDRIs, textures (`worldkit.polyhaven`) | CC0 | 522 models incl. full themed sets: `hidden_alley` (urban street), `smugglers_cove` (coast, ships), `project_lighthouse` (112 props), nature/rocks/trees; no vehicles or construction machinery |
| [NASA 3D Resources](https://github.com/nasa/NASA-3D-Resources) | free, no copyright (follow NASA media guidelines) | real spacecraft for space shots (glb/blend) |

## GPU-only (see gpu.md)

| What | Licence | Notes |
|---|---|---|
| Wan 2.1 / 2.2 VACE via [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | Apache-2.0 (Wan), GPL-3.0 (ComfyUI) | AI realism pass |
| [MMAudio](https://arxiv.org/pdf/2412.15322) | see repo | video-to-audio foley |
| [HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) | Tencent licence, check terms | foley, 12–20 GB VRAM |
| [TRELLIS.2](https://microsoft.github.io/TRELLIS.2) | MIT | image-to-3D |
| Kokoro-82M | Apache-2.0 | narration (also runs on CPU) |

## Considered and rejected (2026-11-29/30)

| Candidate | Why not |
|---|---|
| Infinigen | needs its own Blender build and many GB; nature/indoor generator, worth revisiting for landscapes when disk and time allow |
| KIRI Engine Scatter | Blender 5.0+ only |
| Mixaify, Blender "Retarget" add-on | Blender 5.0+ only; worldkit has its own retargeter |
| CrowdMixer CE | removed from extensions.blender.org (404) |
| Mixamo | needs an Adobe login; CMU covers walks, work, conversation, sitting |
| Real-ESRGAN (ncnn) on an iGPU | 3.7 min/frame (x4plus); fast anime model smears realistic textures |
| Gaea (terrain) | Windows only; free edition limited to 1K exports, non-commercial |
| Physical Starlight & Atmosphere | paid ($58); worth it only for many planet-atmosphere shots |
| F5-TTS | weights CC-BY-NC |
| Stable Audio Open Small | CPU-capable SFX model, but gated on Hugging Face and licence terms reported inconsistently: check before commercial use |
