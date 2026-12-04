"""post/pipeline.py grades each segment at the frame step its frames are numbered with, from the frames the grade
reads. 2026-12-04: the spec's grade.step 2 (a step-2 GPU render) was applied to the realism frames, which are
written at every frame (RIFE would have doubled those shots), and the render fingerprint looked at the render
frames only (realism frames arriving later would not have re-graded the shot)."""
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "post"))
import pipeline as P  # noqa: E402


def _frames(d, nums):
    os.makedirs(d, exist_ok=True)
    for n in nums:
        open(os.path.join(d, f"f_{n:04d}.png"), "wb").close()


def _pipe(root, step=None, spec_step=2):
    p = P.Pipeline.__new__(P.Pipeline)
    p.frames, p.step, p.G, p._step_noted = str(root), step, {"step": spec_step}, set()
    p.S = types.SimpleNamespace(frames="{seg}/frames/f_*.png")
    return p


def test_frame_step_reads_the_numbering():
    assert P.frame_step([f"f_{n:04d}.png" for n in range(1230, 1300, 2)]) == 2
    assert P.frame_step([f"f_{n:04d}.png" for n in range(780, 1109)]) == 1
    assert P.frame_step([f"f_{n:04d}.png" for n in (0, 2, 4, 5, 6, 8)]) == 2      # one odd gap does not decide
    assert P.frame_step(["f_0007.png"]) is None


def test_by_step_groups_segments_for_one_reelpost_call_each():
    assert P.by_step({"A": 1, "F": 2, "G": 2, "D": 1}) == [(1, ["A", "D"]), (2, ["F", "G"])]


def test_realism_frames_are_graded_at_their_own_step(tmp_path):
    _frames(tmp_path / "F" / "frames", range(1230, 1530, 2))                       # step-2 render, 150 frames
    p = _pipe(tmp_path)
    assert p.seg_step("F") == 2 and len(p.seg_frames("F")) == 150
    before = p.seg_fp("F")
    _frames(tmp_path / "F" / "realism" / "frames", range(1230, 1529))              # the realism pass: every frame
    assert os.path.basename(os.path.dirname(p.seg_frames("F")[0])) == "frames"
    assert "realism" in p.seg_frames("F")[0] and p.seg_step("F") == 1
    assert p.seg_fp("F") != before                                                 # the shot is graded again


def test_step_option_forces_every_segment(tmp_path):
    _frames(tmp_path / "A" / "frames", range(0, 120))
    assert _pipe(tmp_path, step=2).seg_step("A") == 2
    assert _pipe(tmp_path, spec_step=2).seg_step("A") == 1
    _frames(tmp_path / "B" / "frames", [5])                                       # one frame: the spec decides
    assert _pipe(tmp_path, spec_step=2).seg_step("B") == 2
