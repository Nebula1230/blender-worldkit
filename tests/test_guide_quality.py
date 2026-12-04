"""The gpu_guide quality (the render the AI realism pass redraws: 720x1280, 2k textures, coarse dicing, 48 spp, clamp
2) and the Blender side of the noise ladder (worldkit/render.py noise_rung: cheapest rung first, up AND down), on a
stand-in scene: no Blender here. 2026-12-04: the pyramid final spent 7.9 h at 1080 / 4k / 256-512 spp on frames the
realism pass then redrew at 720x1280."""
import os
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import worldkit  # noqa: E402
import buildkey  # noqa: E402

# render.py / finish.py import bpy and addon_utils at the top: import them on stand-ins, then take the stand-ins and
# those modules back out, so later tests see a Python without Blender (test_registry checks bpy is never imported)
_before = set(sys.modules)
for _m in ("bpy", "addon_utils"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
from worldkit import finish, render  # noqa: E402
for _m in set(sys.modules) - _before:
    del sys.modules[_m]
for _a in ("finish", "render"):
    if f"worldkit.{_a}" not in _before and hasattr(worldkit, _a):
        delattr(worldkit, _a)


# ---------------------------------------------------------------- a stand-in compositor graph
class Sock:
    def __init__(self, node, name):
        self.node, self.name, self.links, self.default_value = node, name, [], None

    @property
    def is_linked(self):
        return bool(self.links)


class Socks(list):
    def __getitem__(self, k):
        return next(s for s in self if s.name == k) if isinstance(k, str) else list.__getitem__(self, k)


class Node:
    def __init__(self, idname):
        self.bl_idname, self.props = idname, {}
        self.inputs, self.outputs = Socks([Sock(self, "Image")]), Socks([Sock(self, "Image")])

    def get(self, k, d=None):
        return self.props.get(k, d)

    def __setitem__(self, k, v):
        self.props[k] = v


class Link:
    def __init__(self, a, b):
        self.from_socket, self.to_socket = a, b


class Links(list):
    def new(self, a, b):
        for lk in [x for x in b.links if x.to_socket is b]:   # an input takes one link
            self.remove(lk)
        lk = Link(a, b)
        a.links.append(lk)
        b.links.append(lk)
        self.append(lk)
        return lk

    def remove(self, lk):
        lk.from_socket.links.remove(lk)
        lk.to_socket.links.remove(lk)
        list.remove(self, lk)


class Nodes(list):
    def __init__(self, tree):
        super().__init__()
        self.tree = tree

    def new(self, idname):
        n = Node(idname)
        self.append(n)
        return n

    def remove(self, n):
        for s in list(n.inputs) + list(n.outputs):
            for lk in list(s.links):
                self.tree.links.remove(lk)
        list.remove(self, n)


class Tree:
    def __init__(self):
        self.links = Links()
        self.nodes = Nodes(self)


class Scene(dict):
    def __init__(self):
        super().__init__()
        self.render = types.SimpleNamespace(engine="CYCLES", resolution_x=1080, resolution_y=1920,
                                            resolution_percentage=100)
        self.cycles = types.SimpleNamespace(samples=48, adaptive_min_samples=16, sample_clamp_indirect=2.0,
                                            sample_clamp_direct=8.0, volume_step_rate=1.875, adaptive_threshold=0.03,
                                            volume_bounces=1, max_bounces=12, diffuse_bounces=4, glossy_bounces=4,
                                            transmission_bounces=8)
        self.use_nodes = True
        self.node_tree = Tree()
        self.layers = self.node_tree.nodes.new("CompositorNodeRLayers")
        self.comp = self.node_tree.nodes.new("CompositorNodeComposite")
        self.node_tree.links.new(self.layers.outputs["Image"], self.comp.inputs["Image"])

    def despeckles(self):
        return [n for n in self.node_tree.nodes if n.get("wk_despeckle")]

    def composite_source(self):
        return self.comp.inputs["Image"].links[0].from_socket.node


def test_rungs_go_up_cheapest_first_and_come_back_down():
    sc = Scene()
    c = sc.cycles
    assert "despeckle" in render.noise_rung(sc, 1, 48)            # rung 1: the filter only, samples untouched
    assert c.samples == 48 and c.adaptive_min_samples == 16 and len(sc.despeckles()) == 1
    assert sc.composite_source() is sc.despeckles()[0]
    render.noise_rung(sc, 2, 48)
    assert (c.samples, c.adaptive_min_samples, c.sample_clamp_indirect) == (96, 96, 1.0) and len(sc.despeckles()) == 1
    render.noise_rung(sc, 3, 48)
    assert (c.samples, c.sample_clamp_direct, c.volume_step_rate) == (192, 4.0, 0.9375)
    render.noise_rung(sc, 1, 48)                                  # down: the base settings, the filter kept
    assert (c.samples, c.adaptive_min_samples, c.sample_clamp_indirect, c.sample_clamp_direct,
            c.volume_step_rate) == (48, 16, 2.0, 8.0, 1.875)
    assert len(sc.despeckles()) == 1
    assert render.noise_rung(sc, 0, 48) == "no despeckle"          # rung 0: the scene as it was
    assert not sc.despeckles() and sc.composite_source() is sc.layers


def test_a_quality_caps_the_ladder():
    assert finish.NOISE_MAX_RUNG["gpu_guide"] == 1                # despeckle only: no extra samples for a guide
    assert "gpu_final" not in finish.NOISE_MAX_RUNG


def test_guide_preset_is_complete():
    (w, h), step, _, spp = finish.PRESETS["gpu_guide"]
    assert (w, h, step, spp) == (720, 1280, 1, 48)
    assert finish.TEXTURE_LIMIT["gpu_guide"] == "2048" and finish.DICING_RATE["gpu_guide"] == 2.0
    assert finish.GPU_CLEAN["gpu_guide"][0] <= 2.0                # a low clamp: fireflies never start the ladder
    for q in (k for k in finish.PRESETS if k.startswith("gpu")):  # every GPU quality has its tuning and its clamps
        assert q in finish.GPU_TUNING and q in finish.GPU_CLEAN, q


def test_a_build_renders_at_another_quality_with_its_clamps(monkeypatch):
    """render.render_quality (a build reused at another quality) applied samples and bounces but not the clamps and
    minimum samples: a guide rendered from a final's build kept the final's clamp 6 (fireflies, ladder climbs)."""
    monkeypatch.setitem(sys.modules, "worldkit.finish", finish)      # render_quality imports it at call time
    monkeypatch.setattr(worldkit, "finish", finish, raising=False)
    monkeypatch.setattr(finish, "texture_limit", lambda sc, q: None)
    monkeypatch.setattr(finish, "render_detail", lambda sc, q: None)
    sc = Scene()
    sc.cycles.samples, sc.cycles.sample_clamp_indirect, sc.cycles.adaptive_min_samples = 128, 6.0, 32
    render.render_quality(sc, "gpu_guide")
    c = sc.cycles
    assert (sc.render.resolution_x, sc.render.resolution_y) == (720, 1280)
    assert (c.samples, c.sample_clamp_indirect, c.adaptive_min_samples, c.adaptive_threshold) == (48, 2.0, 16, 0.05)


def test_guide_shares_the_gpu_build():
    assert buildkey.quality_class("gpu_guide") == buildkey.quality_class("gpu_final") == "gpu"
    from worldkit.spec import schema
    assert "gpu_guide" in schema.QUALITIES


@pytest.mark.parametrize("q, cap", [("gpu_guide", "2048"), ("gpu_preview", "2048"), ("gpu_final", None)])
def test_buildkey_reads_the_texture_cap_without_blender(q, cap):
    assert buildkey._texture_cap(q) == cap
