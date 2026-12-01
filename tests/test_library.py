import importlib
import json

import pytest


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_LIBRARY", str(tmp_path / "lib"))
    import worldkit.library as L
    return importlib.reload(L)


def _f(tmp_path, name, text="x"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_units_versions_and_search(lib, tmp_path):
    a = lib.add("motion", "haul_lead", files=[_f(tmp_path, "clip.json", "{}")], tags=["egypt", "haul"], licence="CMU mocap")
    assert a.id == "motion/haul_lead" and a["version"] == 1 and a["licence_class"] == "commercial"
    b = lib.add("motion", "haul_lead", files=[_f(tmp_path, "clip.json", "{1}")], tags=["egypt", "haul"], licence="CMU mocap")
    assert b["version"] == 2 and lib.get("motion/haul_lead")["version"] == 2 and lib.get("motion/haul_lead@1")["version"] == 1
    lib.add("head", "headcloth_02", tags=["egypt", "headcloth"], licence="CC0")
    assert [i.id for i in lib.search("haul")] == ["motion/haul_lead"]
    assert [i.id for i in lib.search(kind="head")] == ["head/headcloth_02"]
    assert json.load(open(lib.os.path.join(lib.ROOT, "index.json")))["count"] == 2


def test_recipe_resolves_units_and_licence(lib):
    lib.add("body", "worker_07", licence="CC0")
    lib.add("garment", "kilt_pleated", licence="CC0")
    lib.add("face", "gang_leader_lines", licence="own capture + MediaPipe Apache-2.0")
    lib.add("model", "jar_ai", licence="non-commercial: nvdiffrast")
    ch = lib.add("character", "gang_leader", recipe={"body": "body/worker_07", "garments": ["garment/kilt_pleated"],
                                                      "face": "face/gang_leader_lines"})
    order = [i.id for i in lib.resolve("character/gang_leader")]
    assert order[-1] == "character/gang_leader" and set(order[:-1]) == {"body/worker_07", "garment/kilt_pleated", "face/gang_leader_lines"}
    assert ch["licence_class"] in ("commercial", "unknown")
    s = lib.add("set", "camp_corner", recipe={"props": ["model/jar_ai"]})
    assert s["licence_class"] == "noncommercial"
    assert lib.check_use(["set/camp_corner"], "commercial") and not lib.check_use(["set/camp_corner"], "personal")


def test_recipe_with_missing_unit_fails(lib):
    with pytest.raises(KeyError):
        lib.add("character", "ghost", recipe={"body": "body/nobody"})
    with pytest.raises(ValueError):
        lib.get("notakind/x")
