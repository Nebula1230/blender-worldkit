"""GPU guard rails for Cycles renders (inside Blender).

    from worldkit import gpu
    info = gpu.require_gpu()      # {"backend": "OPTIX", "devices": [...], "nvidia": {...}} or raises

The old behaviour (enable_gpu() returning None and Cycles quietly rendering on the CPU) cost a
whole run once; a gpu_* preset now stops with a clear message instead. Set WORLDKIT_ALLOW_CPU=1
to run a GPU scene on a laptop CPU on purpose (tests, previews).

Telemetry, job tuning and parallel rendering live in scripts/render_scene.sh, outside Blender.
"""
import json
import os
import shutil
import subprocess


def nvidia_info():
    """Name, total memory (MiB) and driver of the first NVIDIA GPU, or {} without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    if not out:
        return {}
    name, mem, drv = [x.strip() for x in out[0].split(",")[:3]]
    return {"name": name, "memory_mib": int(float(mem)), "driver": drv}


def cpu_allowed():
    return os.environ.get("WORLDKIT_ALLOW_CPU") == "1"


def require_gpu():
    """Enable the best Cycles GPU backend; raise if there is none (unless WORLDKIT_ALLOW_CPU=1).

    Returns the info dict, or None when running on the CPU on purpose. Prints one
    machine-readable line `GPU {...}` that scripts/render_scene.sh copies into REPORT.md.
    """
    from . import finish
    found = finish.enable_gpu()
    if found is None:
        if cpu_allowed():
            print("GPU", json.dumps({"backend": None, "note": "CPU on purpose (WORLDKIT_ALLOW_CPU=1)"}), flush=True)
            return None
        raise RuntimeError(
            "worldkit: no Cycles GPU device found (OPTIX/CUDA/HIP/ONEAPI/METAL). Check `nvidia-smi`, "
            "the container's NVIDIA_DRIVER_CAPABILITIES, and Blender's GPU support; "
            "set WORLDKIT_ALLOW_CPU=1 to render on the CPU on purpose.")
    info = {"backend": found[0], "devices": found[1], "nvidia": nvidia_info()}
    print("GPU", json.dumps(info), flush=True)
    return info
