"""Paths used by worldkit. Override with environment variables; defaults live in the repo.

WORLDKIT_DATA       data root (default: <repo>/data)
  ├─ mocap/cmu      CMU BVH clips          (WORLDKIT_CMU to override)
  ├─ mocap/cache    sampled-clip pickles   (WORLDKIT_MOCAP_CACHE)
  └─ polyhaven      Poly Haven downloads   (WORLDKIT_POLYHAVEN)
WORLDKIT_TOOLS      external binaries for post/ (default: <repo>/tools: ffmpeg/, rife/)

Blender extensions (MPFB, OpenScatter, Camera Shakify) are located through their installed
Python modules (bl_ext.<repo>.<id>), so nothing here depends on a user name or home folder.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("WORLDKIT_DATA", os.path.join(REPO, "data"))
CMU = os.environ.get("WORLDKIT_CMU", os.path.join(DATA, "mocap", "cmu"))
MOCAP_CACHE = os.environ.get("WORLDKIT_MOCAP_CACHE", os.path.join(DATA, "mocap", "cache"))
POLYHAVEN = os.environ.get("WORLDKIT_POLYHAVEN", os.path.join(DATA, "polyhaven"))
TOOLS = os.environ.get("WORLDKIT_TOOLS", os.path.join(REPO, "tools"))

# Blender extension repository the add-ons were installed into (`-r user_default`).
EXT_REPO = os.environ.get("WORLDKIT_EXT_REPO", "user_default")


def ext_module(ext_id):
    """Full module name of an installed Blender extension, e.g. bl_ext.user_default.mpfb."""
    return f"bl_ext.{EXT_REPO}.{ext_id}"
