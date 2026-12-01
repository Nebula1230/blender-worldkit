"""Painted marks of Old Kingdom work gangs, as brush-stroke sets for worldkit.decal (1024 x 512 image, y down).

    from worldkit import decal
    from worldkit.kits.egypt_ok import marks
    img = decal.image("crew_mark", marks.crew_mark())

crew_mark(): a gang name in stylised hieratic, Khufu's cartouche (sieve, quail chick, horned viper, chick) and
the masons' levelling line with ticks, painted in that order. Gang names such as "Friends of Khufu" are real
(red-ochre graffiti in the relieving chambers); this particular mark is illustrative: label it as such.
"""
import math

from ... import decal

OCHRE = ((0.30, 0.065, 0.03), (0.52, 0.12, 0.05))          # dark, light red ochre (decal.material colour)


def _chick(S_, cx, cy):
    S_.append(decal.arc(cx, cy, 44, 34, 0.9 * math.pi, 2.35 * math.pi, w=10))
    S_.append(decal.arc(cx + 38, cy - 50, 15, 15, w=9))
    S_.append(decal.line([(cx + 52, cy - 52), (cx + 70, cy - 46)], 7))
    S_.append(decal.line([(cx - 8, cy + 32), (cx - 14, cy + 86)], 8))
    S_.append(decal.line([(cx + 18, cy + 32), (cx + 24, cy + 86)], 8))
    S_.append(decal.line([(cx - 44, cy - 6), (cx - 66, cy + 22)], 8))


def crew_mark():
    S_ = []
    # the gang name, stylised hieratic (left)
    S_.append(decal.line([(112, 112), (116, 250), (110, 402)], 13))
    S_.append(decal.arc(186, 168, 34, 36, 0.15 * math.pi, 1.85 * math.pi, w=11))
    for y in (252, 292, 332):
        S_.append(decal.line([(166, y), (248, y - 4)], 10))
    S_.append(decal.arc(300, 352, 50, 40, 0.0, math.pi, w=12))
    S_.append(decal.line([(332, 118), (362, 196), (334, 276)], 11))
    # the cartouche and its tie
    S_.append(decal.rounded_rect(420.0, 990.0, 95.0, 415.0, 120.0, w=13))
    S_.append(decal.line([(1008, 108), (1006, 402)], 15))
    # Kh: the sieve
    S_.append(decal.arc(505, 255, 56, 56, w=11))
    for y in (228, 255, 282):
        S_.append(decal.line([(462, y), (548, y)], 8))
    _chick(S_, 636, 282)
    S_.append(decal.line([(718 + i * 5.5, 300 - 10 * math.sin(i * 0.55)) for i in range(26)], 11))   # f: horned viper
    S_.append(decal.line([(732, 290), (725, 262)], 7))
    S_.append(decal.line([(746, 288), (751, 262)], 7))
    _chick(S_, 906, 282)
    # the masons' levelling line with ticks (bottom)
    S_.append(decal.line([(30, 476), (1000, 468)], 9))
    for x in range(80, 1000, 130):
        S_.append(decal.line([(x, 452), (x + 2, 492)], 7))
    return S_
