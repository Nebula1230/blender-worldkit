"""Painted marks of Old Kingdom work gangs, as brush-stroke sets for worldkit.decal (1024 x 512 image, y down).

    from worldkit import decal
    from worldkit.kits.egypt_ok import marks
    img = decal.image("crew_mark", marks.crew_mark())                 # "Friends of Khufu", quick and broad
    S = marks.crew_mark("friends_of_khufu", seed=7, slant=0.18)       # another hand: other jitter and slant
    decal.handmade_issues(S) == []                                     # no ruled frame, no ruled guide line

crew_mark(): a gang name dashed off in red ochre with a broad brush, the way quarry and relieving-chamber
graffiti were written: one line of cursive (hieratic-like) signs, read right to left, no cartouche frame and no
ruled levelling line. Every sign is a real one, named by its Gardiner code in GANGS and drawn by SIGNS (simplified
cursive forms: no invented glyphs). Gang names such as "Friends of Khufu" (smrw Hwfw) are attested at Giza; this
particular mark is illustrative: label it as such. Strokes are ~36 px on a 1024 px image (3-4 cm on a 1.1 m wide
mark): readable from a few metres (worldkit.hero.qa flags marks thinner than hero.MIN_STROKE_M).
"""
import math
import random

from ... import decal

OCHRE = decal.OCHRE                                       # dark, light red ochre (decal.material colour)

# gang names as Gardiner sign codes, in reading order (right to left on the stone)
GANGS = {
    "friends_of_khufu": ("S29", "U23", "G43", "Z2", "Aa1", "G43", "I9", "G43"),   # smr-w (plural) | Kh-w-f-w
    "khufu_is_pure": ("Aa1", "G43", "I9", "G43", "D60", "G43"),                     # Hwfw | wab-w (simplified)
}


def _sieve(x, y, h, w):                                   # Aa1, kh: a quick loop with one stroke across it
    r = 0.2 * h
    return [decal.arc(x, y, r, r * 0.95, 0.35 * math.pi, 2.25 * math.pi, n=20, w=w),
            decal.line([(x - 0.6 * r, y - 0.55 * r), (x + 0.65 * r, y + 0.5 * r)], w * 0.8)]


def _chick(x, y, h, w):                                   # G43, w: the hieratic curl of the quail chick
    return [decal.line([(x - 0.05 * h, y - 0.36 * h), (x + 0.12 * h, y - 0.2 * h), (x + 0.1 * h, y + 0.02 * h),
                        (x - 0.1 * h, y + 0.2 * h), (x - 0.02 * h, y + 0.36 * h), (x + 0.16 * h, y + 0.3 * h)], w)]


def _viper(x, y, h, w):                                   # I9, f: a low wavy body, a horn flick at the head
    body = [(x - 0.32 * h + 0.64 * h * i / 10, y + 0.12 * h - 0.07 * h * math.sin(i * 0.7)) for i in range(11)]
    return [decal.line(body, w),
            decal.line([(x - 0.3 * h, y + 0.06 * h), (x - 0.36 * h, y - 0.08 * h)], w * 0.7)]


def _cloth(x, y, h, w):                                   # S29, s: the folded cloth, a stem hooked at the top
    return [decal.line([(x + 0.1 * h, y - 0.3 * h), (x - 0.02 * h, y - 0.38 * h), (x - 0.06 * h, y - 0.2 * h),
                        (x - 0.02 * h, y + 0.38 * h)], w)]


def _chisel(x, y, h, w):                                  # U23, mr: a stem with its head
    return [decal.line([(x, y - 0.38 * h), (x + 0.03 * h, y + 0.38 * h)], w),
            decal.line([(x - 0.12 * h, y - 0.26 * h), (x + 0.14 * h, y - 0.3 * h)], w * 0.8)]


def _plural(x, y, h, w):                                  # Z2: the plural strokes, three quick dabs
    return [decal.line([(x + dx, y + 0.12 * h), (x + dx + 2, y + 0.3 * h)], w * 0.75) for dx in (-0.12 * h, 0.0, 0.12 * h)]


def _vase(x, y, h, w):                                    # D60, wab (simplified): a pouring vessel and its stream
    return [decal.arc(x, y + 0.12 * h, 0.12 * h, 0.2 * h, -0.4 * math.pi, 1.4 * math.pi, n=16, w=w),
            decal.line([(x + 0.12 * h, y - 0.1 * h), (x + 0.26 * h, y - 0.34 * h)], w * 0.8)]


SIGNS = {"Aa1": (_sieve, 0.5), "G43": (_chick, 0.36), "I9": (_viper, 0.72), "S29": (_cloth, 0.32),
         "U23": (_chisel, 0.34), "Z2": (_plural, 0.36), "D60": (_vase, 0.5)}   # code -> (draw, advance in h)


def crew_mark(gang="friends_of_khufu", seed=4, slant=0.12, width=36.0, size=(1024, 512), h=None):
    """Strokes of a gang name: GANGS[gang] signs right to left, centred, brush `width` px, slanted like a quick
    hand (`slant` = shear of x by -y), each stroke and point jittered (seeded). h: sign height in px (default:
    fits the image). Paint order = reading order, so a decal reveal writes the name as a scribe would."""
    codes = GANGS[gang]
    W, H = size
    rnd = random.Random(seed)
    h = h or min(0.62 * H, 0.92 * W / sum(SIGNS[c][1] for c in codes))
    adv = [SIGNS[c][1] * h for c in codes]
    x = W / 2 + sum(adv) / 2
    yc = H * 0.5
    out = []
    for c, a in zip(codes, adv):
        draw = SIGNS[c][0]
        cx, cy = x - a / 2, yc + rnd.uniform(-0.04, 0.04) * h
        for pts, w in draw(cx, cy, h, width * rnd.uniform(0.9, 1.1)):
            ox, oy = rnd.uniform(-3.0, 3.0), rnd.uniform(-3.0, 3.0)
            out.append(([(px - slant * (py - yc) + ox + rnd.uniform(-1.2, 1.2), py + oy + rnd.uniform(-1.2, 1.2))
                         for px, py in pts], w))
        x -= a
    return out
