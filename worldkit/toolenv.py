"""Interpreter of a tool's Python environment (no Blender needed). Same rule as scripts/lib/pyenv.sh `env_python`:

    tools/<name>/PYTHON  (written by make_env: a venv, or the conda env "wk-<name>" where venvs are refused)
    tools/<name>/.venv/bin/python  (installs made before PYTHON files)
    then each legacy path given (relative to tools/)

    from worldkit import toolenv; toolenv.python("MMAudio")      # path or None
    python3 -I worldkit/toolenv.py MMAudio                         # prints it, exit 1 when not installed

<name> may also be an absolute tool directory. tools/ is $WORLDKIT_TOOLS, else <repo>/tools.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tools_dir():
    return os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools")


def python(name, *legacy):
    tools = tools_dir()
    root = name if os.path.isabs(name) else os.path.join(tools, name)
    cands = []
    rec = os.path.join(root, "PYTHON")
    if os.path.isfile(rec):
        with open(rec) as fh:
            cands.append(fh.readline().strip())
    cands.append(os.path.join(root, ".venv", "bin", "python"))
    cands += [p if os.path.isabs(p) else os.path.join(tools, p) for p in legacy]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    if parked(os.path.basename(root)):
        print(f"toolenv: {os.path.basename(root)} is parked: bash scripts/studio_files.sh unpark "
              f"{os.path.basename(root)}", file=sys.stderr)
    return None


def parked(name):
    """True when scripts/studio_files.sh parked this env (archived to keep the workspace under a file limit)."""
    root = "/teamspace/studios/this_studio" if os.path.isdir("/teamspace/studios/this_studio") else os.path.expanduser("~")
    d = os.environ.get("WORLDKIT_PARKED") or os.path.join(os.environ.get("WORLDKIT_STUDIO_ROOT") or root, ".worldkit_parked")
    return os.path.isfile(os.path.join(d, name + ".path"))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: toolenv.py NAME [LEGACY_PATH ...]")
    p = python(*sys.argv[1:])
    if not p:
        sys.exit(1)
    print(p)
