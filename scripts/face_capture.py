#!/usr/bin/env python3
"""Phone video of a face -> per-frame ARKit blendshape weights + head rotation, with MediaPipe Face Landmarker
(Apache-2.0 code and model; CPU is enough). Feed the JSON to worldkit.characters.face_keys(ch, json).

    $(python3 -I worldkit/toolenv.py mediapipe mediapipe-venv/bin/python) scripts/face_capture.py VIDEO.mp4 OUT.json [--mirror] [--every 1]

JSON: {"fps", "names": [52 ARKit names], "frames": [[weights] | null], "head": [[yaw, pitch, roll] deg | null],
"source", "generator", "license"}. null = no face found in that frame (face_keys holds the previous pose).
--mirror swaps Left/Right names (a selfie video recorded mirrored). Needs scripts/characters_setup.sh once.
"""
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(os.environ.get("WORLDKIT_CHARACTERS", os.path.join(os.environ.get("WORLDKIT_DATA", os.path.join(REPO, "data")),
                                                                         "characters")), "mediapipe", "face_landmarker.task")


def head_angles(M):
    """(yaw, pitch, roll) degrees from MediaPipe's facial transformation matrix (rows)."""
    r = [[M[i][j] for j in range(3)] for i in range(3)]
    yaw = math.degrees(math.atan2(r[0][2], r[2][2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1][2]))))
    roll = math.degrees(math.atan2(r[1][0], r[1][1]))
    return [round(yaw, 2), round(pitch, 2), round(roll, 2)]


def swap_lr(n):
    return n.replace("Left", "\0").replace("Right", "Left").replace("\0", "Right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--every", type=int, default=1, help="analyse every Nth frame (fps divided accordingly)")
    a = ap.parse_args()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    if not os.path.exists(a.model):
        sys.exit(f"face_capture: {a.model} missing (bash scripts/characters_setup.sh)")
    opts = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.VIDEO, num_faces=1,
                                        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    names, frames, head = None, [], []
    i = 0
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % a.every:
                i += 1
                continue
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            i += 1
            if not res.face_blendshapes:
                frames.append(None)
                head.append(None)
                continue
            cats = [c for c in res.face_blendshapes[0] if c.category_name != "_neutral"]
            if names is None:
                names = [swap_lr(c.category_name) if a.mirror else c.category_name for c in cats]
            frames.append([round(float(c.score), 4) for c in cats])
            head.append(head_angles(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None)
    cap.release()
    found = sum(f is not None for f in frames)
    out = {"fps": fps / a.every, "names": names or [], "frames": frames, "head": head, "source": os.path.basename(a.video),
           "generator": "MediaPipe Face Landmarker (blendshapes V2)", "license": "Apache-2.0"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print(f"FACE {a.video}: {len(frames)} frames @ {out['fps']:.2f} fps, face in {found}, {len(names or [])} units -> {a.out}")


if __name__ == "__main__":
    main()
