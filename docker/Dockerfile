# syntax=docker/dockerfile:1
# blender-worldkit environment image: the tools only (Blender 4.5 + extensions, post tools, Python envs, compiled CUDA
# extensions). No code, no keys, no model weights:
#   - code is cloned at the pinned commits when a job starts (job.json build_inputs, scripts/codecheck.py);
#   - keys come in as environment variables at launch;
#   - weights and data come from storage at run time.
# The image runs the same setup scripts as a Lightning Studio prefetch (scripts/prefetch_all.sh), so both give the
# same tools. Build it with docker/build.sh (tag = docker/tag.py: hash of the target's stages and the files they
# copy); see docs/gpu.md "Container image".
#
# Stages are one chain, so the targets share their layers in the registry:
#   render   core + chars                  Cycles/Eevee renders, post, characters (MediaPipe)     ~4 GB
#   gen3d    render + trellis + autorig    image-to-3D (TRELLIS) and auto-rigging (UniRig)        ~20 GB
#   ai       gen3d + comfyui + mmaudio + motion   realism pass env, AI foley, text-to-motion      ~35 GB
# Not baked in: Wan weights (10-35 GB, from storage) and GVHMR mocap (non-commercial, needs your SMPL files).
# CUDA extensions are compiled for T4, A100, A10/L4/4090/L40S and H100 (TORCH_CUDA_ARCH_LIST). Blackwell cards
# (RTX 5090, B200) need CUDA >= 12.8, which the TRELLIS env (cu121) does not have: render on them, not gen3d.

ARG BASE=ubuntu:22.04
FROM ${BASE} AS base
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    WORLDKIT_HOME=/opt/worldkit \
    WORLDKIT_TOOLS=/opt/worldkit/tools \
    WORLDKIT_DATA=/opt/worldkit/data \
    WORLDKIT_CONDA=/opt/worldkit/miniforge \
    WORLDKIT_PREFETCH=1 \
    WORLDKIT_PREFETCH_LOG=/opt/worldkit/prefetch.log \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all
# bootstrap only: the setup scripts install their own system libraries; compilers for the CUDA extensions
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      bash ca-certificates curl git build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*
# each stage copies only the setup files its own steps read, right before them: a change to one tool's setup rebuilds
# that step and the ones after it, never the stages before (docker/tag.py hashes each target the same way)
WORKDIR /opt/worldkit/setup
COPY scripts/lib/ scripts/lib/
COPY scripts/prefetch_all.sh scripts/studio_files.sh scripts/
RUN mkdir -p "$WORLDKIT_TOOLS" "$WORLDKIT_DATA"

FROM base AS render
COPY scripts/setup.sh scripts/gpu_cloud_setup.sh scripts/cloud_setup.sh scripts/
# the install archives (Blender tarball, extension and asset-pack zips: ~0.8 GB) go in the same layer, so the image never holds them
RUN bash scripts/prefetch_all.sh --strict --only core && rm -rf "$WORLDKIT_TOOLS/downloads"
COPY scripts/characters_setup.sh scripts/characters_assets.json scripts/
COPY assets/vendor/quaternius/ assets/vendor/quaternius/
RUN bash scripts/prefetch_all.sh --strict --only chars
# every resolver also falls back to PATH; BLENDER is the first place they look
RUN ln -sf "$WORLDKIT_TOOLS/blender/blender" /usr/local/bin/blender \
 && ln -sf "$WORLDKIT_TOOLS/ffmpeg/ffmpeg" /usr/local/bin/ffmpeg \
 && ln -sf "$WORLDKIT_TOOLS/ffmpeg/ffprobe" /usr/local/bin/ffprobe \
 && ln -sf "$WORLDKIT_TOOLS/rclone/rclone" /usr/local/bin/rclone \
 && blender --version | head -1 && ffmpeg -version | head -1 && rclone version | head -1
ENV BLENDER=/opt/worldkit/tools/blender/blender \
    WORLDKIT_BLENDER=/opt/worldkit/tools/blender/blender
WORKDIR /workspace

FROM render AS gen3d
# each AI step drops the download caches it leaves (conda packages, pip wheels: ~1 GB a step) in its own layer
WORKDIR /opt/worldkit/setup
COPY scripts/gen3d_setup.sh scripts/
RUN bash scripts/prefetch_all.sh --strict --only trellis \
 && "$WORLDKIT_CONDA/bin/conda" clean -afyq && rm -rf /root/.cache/pip
COPY scripts/autorig_setup.sh scripts/
RUN bash scripts/prefetch_all.sh --strict --only autorig \
 && "$WORLDKIT_CONDA/bin/conda" clean -afyq && rm -rf /root/.cache/pip
WORKDIR /workspace

FROM gen3d AS ai
WORKDIR /opt/worldkit/setup
# ComfyUI and MMAudio: scripts/ai_setup.sh, copied here only (a change to it rebuilds ai, never render)
COPY scripts/ai_setup.sh scripts/
RUN bash scripts/prefetch_all.sh --strict --only comfyui \
 && "$WORLDKIT_CONDA/bin/conda" clean -afyq && rm -rf /root/.cache/pip
RUN bash scripts/prefetch_all.sh --strict --only mmaudio \
 && "$WORLDKIT_CONDA/bin/conda" clean -afyq && rm -rf /root/.cache/pip
COPY scripts/motiongen_setup.sh scripts/
RUN bash scripts/prefetch_all.sh --strict --only motion \
 && "$WORLDKIT_CONDA/bin/conda" clean -afyq && rm -rf /root/.cache/pip
WORKDIR /workspace
