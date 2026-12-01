"""Engine plug-ins: thin adapters that register the engine's modules in worldkit.registry, with no behaviour of
their own. Every module here is imported by `registry.load_plugins()`; none imports bpy (or the module it wraps)
at import time, so specs validate and the catalogue builds outside Blender.

    world.py    terrain, sky, atmosphere, water, vegetation, placement, fauna, volumes, scene basics
    hero.py     hero make / adopt / swap / point / finish, decal marks, light cards, hero builders
    camera.py   camera keys, path, follow, smooth, rig, breathe, framing check (TODO-recheck: camera.py in flux)
    render.py   compositor look, adaptive subdivision
    assets.py   Poly Haven models / materials / HDRIs, Sketchfab (licence-filtered), TRELLIS 3D (AI), museum photos
    post.py     post fragments for reel.json: sound cues and beds, overlay components, music layers (TODO-recheck)

Adapters take (ctx, **params): ctx is worldkit.spec.project.StepCtx (scene, results, obj(), rng(), log()).
"""
