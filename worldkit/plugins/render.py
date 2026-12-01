"""Render-finish plug-ins (worldkit.finish). The render preset itself comes from the shot's quality (job.json);
these add the compositor look and true displacement on hero surfaces."""
from ..registry import P, register


@register("finish.look", doc="Compositor finish: depth haze from the mist pass (sky untouched), bloom, lens "
          "dispersion and distortion, exposure.",
          params={"haze": P("float", 0.0, range=(0, 1)), "haze_color": P("color", [0.75, 0.78, 0.82]),
                  "haze_start": P("float", 5.0), "haze_depth": P("float", 120.0), "bloom": P("float", 0.0, range=(0, 2)),
                  "dispersion": P("float", 0.0, range=(0, 1)), "distortion": P("float", 0.0, range=(-1, 1)),
                  "exposure": P("float", 0.0, range=(-10, 10))},
          cost="free", licence="procedural", stage="preset", example={"bloom": 0.2, "haze": 0.1})
def look(ctx, haze, haze_color, haze_start, haze_depth, bloom, dispersion, distortion, exposure):
    from worldkit import finish
    return finish.look(ctx.scene, haze=haze, haze_color=tuple(haze_color), haze_start=haze_start, haze_depth=haze_depth,
                       bloom=bloom, dispersion=dispersion, distortion=distortion, exposure=exposure)


@register("finish.displace", doc="True micro-displacement on a hero surface (Cycles adaptive subdivision; the shot "
          "config needs displacement: true). Keep it to small, close objects: it tessellates at render time.",
          params={"object": P("obj"), "dicing_rate": P("float", 1.0, range=(0.1, 16))},
          cost="gpu-heavy", licence="procedural", stage="detail", example={"object": "@hero.block.obj", "dicing_rate": 1.0})
def displace(ctx, object, dicing_rate):
    from worldkit import finish
    return finish.adaptive_subdivision(ctx.obj(object), dicing_rate=dicing_rate)
