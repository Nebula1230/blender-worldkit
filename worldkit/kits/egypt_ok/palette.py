"""The Old Kingdom / Giza palette: one albedo per material class, and the rules that map material names to it.
worldkit.lookdev.calibrate_scene(PALETTE, RULES) brings every matching material to its class albedo, so sand and
stone match from shot to shot whatever code or texture made them. A video can override any entry:

    from worldkit.kits.egypt_ok import palette
    pal = dict(palette.PALETTE, desert_sand={"linear": (0.40, 0.31, 0.22)})
    CONFIG[shot]["palette"] = (pal, palette.RULES)          # worldkit.shot applies it after the shot is built

Linear albedos, set (2026-12-02) from the measured means of the kit's and the reference video's materials, at the
middle of each class so the overall exposure is kept: before, the same stone ranged 0.12-0.57 and the same sand
0.22-0.45 between shots. Giza's local limestone is buff-grey (less saturated than the sandstone scans), Tura's
fine limestone pale, the desert a beige gravel-sand (one value for the plateau and the terrain), tafla grey-beige.
"""


def _lin(r, g, b):
    return {"linear": (r, g, b)}


PALETTE = {
    "desert_sand": _lin(0.38, 0.30, 0.21),
    "plateau_gravel": _lin(0.38, 0.30, 0.21),      # the same ground as the open desert: no seam between shots
    "wet_sand": _lin(0.21, 0.16, 0.105),
    "wet_stone": _lin(0.22, 0.19, 0.15),          # masonry at the waterline (quays): darker than the dry courses
    "silt": _lin(0.16, 0.12, 0.085),
    "core_limestone": _lin(0.40, 0.345, 0.27),
    "core_weathered": _lin(0.36, 0.31, 0.24),
    "tura_limestone": _lin(0.58, 0.54, 0.47),
    "tafla": _lin(0.30, 0.26, 0.205),
    "mudbrick": _lin(0.23, 0.155, 0.085),
    "mud_plaster": _lin(0.26, 0.20, 0.135),
    "granite": _lin(0.25, 0.12, 0.10),
}

# (palette key, material-name globs); first match wins, Blender's ".001" copies included
RULES = [
    ("wet_sand", ["wet_sand*"]),
    ("wet_stone", ["quay_wet*"]),
    ("silt", ["silt*"]),
    ("plateau_gravel", ["plateau*"]),
    ("desert_sand", ["sand*", "dune*", "desert*", "terrain_blend*"]),
    ("tura_limestone", ["tura*", "casing*", "white_block*", "causeway_stone*", "pave*"]),
    ("core_weathered", ["ruin*"]),
    ("core_limestone", ["core_stone*", "core_inst*", "crow_stone*", "chevron*", "fallen*", "rubble*", "debris*",
                        "nfc_limestone*", "block_stone*", "stair_stone*", "quarry*", "quay*",
                        "mastaba*"]),
    ("tafla", ["tafla*"]),
    ("mudbrick", ["mudbrick*"]),
    ("mud_plaster", ["mud_plaster*"]),
    ("granite", ["granite*"]),
]
