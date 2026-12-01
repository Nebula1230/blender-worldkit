#!/usr/bin/env python3
"""Video of a person -> a motion folder for worldkit.characters, with MediaPipe Pose Landmarker (BlazePose GHUM 3D;
Apache-2.0 code and model, no SMPL: the commercial-safe video-to-motion path; CPU is enough).

    $(python3 -I worldkit/toolenv.py mediapipe mediapipe-venv/bin/python) scripts/pose_capture.py VIDEO.mp4 $WORLDKIT_MOTIONS/<name> [--every 1]

Writes <dir>/motion.json ({"layout": "mediapipe33", "fps", "up": "z", "frames": [[33 x [x, y, z]] | null]}, metric
world landmarks around the hips, turned to Blender's Z-up with the performer's left on +X when facing the camera)
and info.json (generator, licence, commercial: true). In place: world landmarks carry no root travel.
Then: worldkit.characters.animate(ch, "<name>") retargets it like any CMU clip (any humanoid character).
For stronger, world-grounded capture (non-commercial licences) see scripts/videomocap.sh.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(os.environ.get("WORLDKIT_CHARACTERS", os.path.join(os.environ.get("WORLDKIT_DATA", os.path.join(REPO, "data")),
                                                                         "characters")), "mediapipe", "pose_landmarker_full.task")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--min-visibility", type=float, default=0.3)
    a = ap.parse_args()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    if not os.path.exists(a.model):
        sys.exit(f"pose_capture: {a.model} missing (bash scripts/characters_setup.sh)")
    opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i = [], 0
    with vision.PoseLandmarker.create_from_options(opts) as lm:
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
            if not res.pose_world_landmarks:
                frames.append(None)
                continue
            W = res.pose_world_landmarks[0]
            vis = sum(p.visibility for p in W) / len(W)
            # image axes (x right, y down, z away from the camera) -> Blender (X = x, Y = z, Z = -y): right-handed,
            # a performer facing the camera faces -Y with the left side on +X (MPFB's convention)
            frames.append([[round(p.x, 4), round(p.z, 4), round(-p.y, 4)] for p in W] if vis >= a.min_visibility else None)
    cap.release()
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({"layout": "mediapipe33", "fps": fps / a.every, "up": "z", "frames": frames},
              open(os.path.join(a.out_dir, "motion.json"), "w"))
    json.dump({"generator": "MediaPipe Pose Landmarker (BlazePose GHUM 3D)", "license": "Apache-2.0", "commercial": True,
               "source": os.path.basename(a.video), "fps": fps / a.every},
              open(os.path.join(a.out_dir, "info.json"), "w"), indent=1)
    print(f"POSE {a.video}: {len(frames)} frames, body in {sum(f is not None for f in frames)} -> {a.out_dir}")


if __name__ == "__main__":
    main()
