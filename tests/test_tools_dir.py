"""Every tool lookup honours $WORLDKIT_TOOLS. The container image installs the tools at a fixed path outside the
checkout (/opt/worldkit/tools), so a lookup hard-wired to <repo>/tools misses Blender, ffmpeg or ComfyUI there
(gpu_cloud_setup.sh checked Cycles with $REPO/tools/blender/blender while setup.sh had installed it in $TOOLS)."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# <repo>/tools spelled out in shell ($REPO/tools, ${REPO}/tools) or Python (join(REPO, "tools"), join(<dirname>, "tools"))
HARD = re.compile(r'\$\{?REPO\}?/tools\b|REPO, "tools"|\), "tools",')


def _sources():
    for top in ("scripts", "post", "worldkit"):
        for d, _, files in os.walk(os.path.join(ROOT, top)):
            for f in files:
                if f.endswith((".py", ".sh")):
                    yield os.path.join(d, f)


def test_tool_paths_honour_worldkit_tools():
    bad = []
    for p in _sources():
        with open(p, encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                if HARD.search(line) and "WORLDKIT_TOOLS" not in line and not line.lstrip().startswith("#"):
                    bad.append(f"{os.path.relpath(p, ROOT)}:{n}: {line.strip()}")
    assert not bad, "tool path ignores $WORLDKIT_TOOLS:\n" + "\n".join(bad)
