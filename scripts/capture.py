#!/usr/bin/env python3
"""Your own videos -> reusable units in the asset library (worldkit.library), one unit per performance.

    python3 scripts/capture.py face   VIDEO.mp4 gang_leader_lines [--mirror] [--tags egypt,leader]
    python3 scripts/capture.py motion VIDEO.mp4 haul_lead [--tags haul] [--gpu]       # --gpu: GVHMR (non-commercial)
    python3 scripts/capture.py list

face   -> library "face/<name>": per-frame ARKit expression weights + head rotation (MediaPipe, CPU, Apache-2.0).
          Any character with MPFB face units plays it: worldkit.characters.face_keys(ch, lib.get("face/<name>")...).
motion -> library "motion/<name>": body motion (MediaPipe pose on CPU, commercial-safe; or GVHMR on the GPU with
          --gpu, world-grounded, non-commercial). Any humanoid plays it: worldkit.characters.animate(ch, ...).
Each unit keeps the source video's name, date and licence; the video itself stays where it is (not copied) unless
--keep-video. Record with docs/capture.md.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from worldkit import library as lib  # noqa: E402
from worldkit import toolenv  # noqa: E402


def _py():
    # the mediapipe env of scripts/characters_setup.sh (tools/mediapipe/PYTHON; mediapipe-venv: older installs)
    return toolenv.python("mediapipe", "mediapipe-venv/bin/python") or sys.executable


def face(video, name, mirror=False, tags=(), keep_video=False):
    out = os.path.join(tempfile.mkdtemp(prefix="wkcap_"), "face.json")
    cmd = [_py(), os.path.join(REPO, "scripts", "face_capture.py"), video, out] + (["--mirror"] if mirror else [])
    subprocess.run(cmd, check=True)
    d = json.load(open(out))
    n = sum(1 for f in d.get("frames", []) if f)
    it = lib.add("face", name, files=[out] + ([video] if keep_video else []), tags=list(tags) + ["capture", "face"],
                 licence="own capture; MediaPipe Apache-2.0",
                 source={"video": os.path.basename(video), "frames": len(d.get("frames", [])), "tracked": n, "fps": d.get("fps")},
                 note=f"{n}/{len(d.get('frames', []))} frames tracked", move=True)
    print(f"stored {it.id}@{it['version']}: {it['note']}")
    return it


def motion(video, name, tags=(), gpu=False, keep_video=False):
    tmp = tempfile.mkdtemp(prefix="wkcap_")
    if gpu:
        env = dict(os.environ, WORLDKIT_MOTIONS=tmp, WORLDKIT_ALLOW_NONCOMMERCIAL="1")
        subprocess.run(["bash", os.path.join(REPO, "scripts", "videomocap.sh"), video, name], check=True, env=env)
        mdir = os.path.join(tmp, name)
        licence = "non-commercial: GVHMR + SMPL"
    else:
        mdir = os.path.join(tmp, name)
        subprocess.run([_py(), os.path.join(REPO, "scripts", "pose_capture.py"), video, mdir], check=True)
        licence = "own capture; MediaPipe Apache-2.0"
    files = [os.path.join(mdir, f) for f in sorted(os.listdir(mdir))] if os.path.isdir(mdir) else []
    if not files:
        raise SystemExit(f"capture: no motion produced for {video} (see the messages above)")
    it = lib.add("motion", name, files=files + ([video] if keep_video else []), tags=list(tags) + ["capture", "motion"],
                 licence=licence, source={"video": os.path.basename(video), "method": "gvhmr" if gpu else "mediapipe"},
                 note=f"from {os.path.basename(video)}", move=True)
    print(f"stored {it.id}@{it['version']} ({it['licence_class']})")
    return it


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for k in ("face", "motion"):
        p = sub.add_parser(k)
        p.add_argument("video")
        p.add_argument("name")
        p.add_argument("--tags", default="")
        p.add_argument("--keep-video", action="store_true")
        if k == "face":
            p.add_argument("--mirror", action="store_true")
        else:
            p.add_argument("--gpu", action="store_true")
    sub.add_parser("list")
    a = ap.parse_args()
    tags = [t for t in getattr(a, "tags", "").split(",") if t]
    if a.cmd == "face":
        face(a.video, a.name, a.mirror, tags, a.keep_video)
    elif a.cmd == "motion":
        motion(a.video, a.name, tags, a.gpu, a.keep_video)
    else:
        for it in lib.search(tags=["capture"]):
            print(f"{it.id}@{it['version']}  {it.get('licence_class')}  {it.get('note', '')}")


if __name__ == "__main__":
    main()
