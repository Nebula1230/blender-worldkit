"""Medieval Cairo (Mamluk era, 13th-16th c.) building blocks. Small for now: a masonry wall that reuses older
dressed stone (spolia), e.g. white Tura casing blocks taken from the Giza pyramids, among rougher local stone.

    from worldkit.kits import medieval_cairo as MC
    root, hero = MC.wall("street_wall", length=12, height=6, origin=(0, 0, 0), facing=0.0, seed=3,
                         hero_at=(0.55, 0.42), arch=dict(at=0.25, width=2.2, height=3.4))
    # hero: one reused casing block (origin bottom centre, front face -Y in the wall's frame) to mark and track
    from worldkit.kits.medieval_cairo import street
    street.minaret("minaret", (9, 62, 0), height=42)               # the skyline cue: where and when we are

Materials are box-projected Poly Haven scans (worldkit.polyhaven); configure(pbr=callable) swaps the loader
(callable(name, asset_id, tile, **kw) -> material), like the egypt_ok kit.
"""
from .wall import CONFIG, configure, wall  # noqa: F401
