"""Breathing ring camera: speed profiles, pauses and the look back (worldkit.loops)."""
import math

import pytest

from worldkit import loops
from test_blender_motion import run_blender

TAU = 2 * math.pi


def test_ring_angles_close_one_lap_and_breathe():
    N, rooms = 1584, 11
    v = loops.ring_speed(rooms, slow=0.45, fast=1.6)
    ang = loops.ring_angles(N, v)
    assert ang[0] == 0.0 and abs(ang[-1] - TAU) < 1e-9
    steps = [b - a for a, b in zip(ang, ang[1:])]
    assert min(steps) > 0                                         # never stops, never reverses
    per_room = N // rooms
    at_room = steps[0]                                            # room 0's centre: the slowest
    at_door = steps[per_room // 2]                                # half-way to room 1: the fastest
    assert at_door / at_room == pytest.approx(1.6 / 0.45, rel=0.03)
    assert abs(sum(steps) - TAU) < 1e-9


def test_stop_pauses_and_bad_speeds_refuse():
    s = loops.stop(0.5, 0.1, depth=0.9)
    assert s(0.5) == pytest.approx(0.1) and s(0.2) == 1.0 and s(0.56) == 1.0
    with pytest.raises(ValueError):
        loops.ring_angles(100, lambda u: math.cos(TAU * u))       # goes backwards half the lap
    with pytest.raises(ValueError):
        loops.ring_speed(4, slow=1.2, fast=1.0)
    with pytest.raises(ValueError):
        loops.stop(0.5, 1.5)


def test_look_yaw_turns_once_inside_its_window():
    lk = [{"at": 0.8, "width": 0.1}]
    assert loops.look_yaw(0.0, lk) == 0.0 and loops.look_yaw(0.749, lk) == 0.0
    assert loops.look_yaw(0.8, lk) == pytest.approx(math.pi)      # half way: looking straight back
    assert loops.look_yaw(0.86, lk) == pytest.approx(TAU)
    assert loops.look_yaw(0.8, [{"at": 0.8, "width": 0.1, "turns": -1}]) == pytest.approx(-math.pi)


def test_breathing_ring_camera_loops_looks_back_and_times_rooms(tmp_path):
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import loops
        sc = bpy.context.scene
        N, R = 264, 17.5
        rig, cam = loops.ring_camera(sc, R, N, start=0, speed=loops.ring_speed(11),
                                     looks=[{"at": 0.8, "width": 0.08}])
        loops.mark(sc, N, start=0)
        def view(f):
            sc.frame_set(f)
            d = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
            p = cam.matrix_world.translation
            tangent = Vector((-p.y, p.x, 0)).normalized()          # counter-clockwise travel
            return d.dot(tangent), p.copy()
        fwd0, p0 = view(0)
        back, _ = view(round(loops.ring_frame_at(rig, 0.8)))
        fwd_after, _ = view(round(N * 0.9))
        _, pN = view(N)
        f3 = loops.ring_frame_at(rig, 3 / 11)
        sc.frame_set(round(f3))
        ang3 = math.atan2(cam.matrix_world.translation.y, cam.matrix_world.translation.x) % (2 * math.pi)
        plain_rig, _ = loops.ring_camera(sc, R, N, start=0, name="plain")
        plain_keys = len(plain_rig.animation_data.action.fcurves[0].keyframe_points)
        RESULT = dict(check=[list(map(str, r)) for r in loops.check(sc, N, 0)], fwd0=fwd0, back=back,
                      fwd_after=fwd_after, seam=(pN - p0).length, ang3=ang3, f3=f3, plain_keys=plain_keys,
                      plain_frame=loops.ring_frame_at(plain_rig, 0.25))
    """)
    assert res["check"] == []
    assert res["fwd0"] > 0.95 and res["fwd_after"] > 0.95         # looking down the corridor
    assert res["back"] < -0.95                                    # the one look back
    assert res["seam"] < 1e-4
    assert res["ang3"] == pytest.approx(TAU * 3 / 11, abs=0.03)
    assert 0 < res["f3"] < 264 * 0.8
    assert res["plain_keys"] == 2 and res["plain_frame"] == pytest.approx(66.0)   # existing videos unchanged


def test_look_across_the_seam_is_refused(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import loops
        try:
            loops.ring_camera(bpy.context.scene, 10, 100, looks=[{"at": 0.99, "width": 0.05}])
            RESULT = "accepted"
        except ValueError as e:
            RESULT = str(e)
    """)
    assert "seam" in res


def test_keys_repeat_every_loop_and_refuse_a_jump(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import loops
        bpy.ops.mesh.primitive_uv_sphere_add()
        o = bpy.context.object
        loops.keys(o, "location", 2, [(0, 0.0), (40, 3.0)], 100, start=0)
        sc = bpy.context.scene
        vals = []
        for f in (0, 40, 100, 140):
            sc.frame_set(f)
            vals.append(o.location.z)
        try:
            loops.keys(o, "location", 0, [(0, 0.0), (100, 1.0)], 100, start=0)
            jump = "accepted"
        except ValueError as e:
            jump = str(e)
        try:
            loops.keys(o, "location", 1, [(10, 1.0)], 100, start=0)
            nostart = "accepted"
        except ValueError as e:
            nostart = str(e)
        from worldkit import previz
        previz.clay(sc, percent=40)
        RESULT = dict(vals=vals, jump=jump, nostart=nostart, engine=sc.render.engine,
                      colour=sc.display.shading.color_type, pct=sc.render.resolution_percentage)
    """)
    v = res["vals"]
    assert v[0] == pytest.approx(0) and v[1] == pytest.approx(3) and v[2] == pytest.approx(0) and v[3] == pytest.approx(3)
    assert "come back" in res["jump"] and "loop start" in res["nostart"]
    assert res["engine"] == "BLENDER_WORKBENCH" and res["colour"] == "SINGLE" and res["pct"] == 40
