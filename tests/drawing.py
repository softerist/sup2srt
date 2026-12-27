"""
Subtitle images for the tests. Music notes are drawn from their parts, because Pillow's font has none.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

Shape = list[tuple[float, float]]

SCALE = 8                       # Shapes are drawn larger and then reduced, which softens their edges;
MARGIN = 4


def box(left: float, top: float, right: float, bottom: float) -> Shape:
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def oval(x: float, y: float, width: float, height: float, tilt: float = 0) -> Shape:
    """
    An ellipse around (x, y), whose right side is turned up by 'tilt' degrees.
    """
    turn = math.radians(-tilt)
    points = []
    for step in range(48):
        angle = math.tau * step / 48
        a, b = width / 2 * math.cos(angle), height / 2 * math.sin(angle)
        points.append((x + a * math.cos(turn) - b * math.sin(turn), y + a * math.sin(turn) + b * math.cos(turn)))
    return points


def moved(shape: Shape, x: float, y: float = 0) -> Shape:
    return [(a + x, b + y) for a, b in shape]


# The parts of a note. All lengths are shares of its height, and (0, 0) is its upper left corner;
STEM = box(0.36, 0, 0.43, 0.86)
HEAD = oval(0.215, 0.86, 0.43, 0.27, tilt=15)
FLAG = [(0.43, 0), (0.5, 0.16), (0.74, 0.34), (0.7, 0.56), (0.62, 0.36), (0.43, 0.24)]
BEAM = box(0.36, 0, 1.06, 0.13)

SINGLE = [STEM, HEAD, FLAG]
BEAMED = [STEM, HEAD, BEAM, moved(STEM, 0.63), moved(HEAD, 0.63)]


def draw(shapes: list[Shape], height: int = 48, lean: float = 0, holes: tuple[Shape, ...] = ()) -> np.ndarray:
    """
    The shapes in bright grey on black, 'height' pixels high, with their upper ends moved to the
    right by 'lean'.
    """
    room = max(0.0, -lean)
    size = math.ceil((1.5 + abs(lean)) * height) + 2 * MARGIN, math.ceil(1.1 * height) + 2 * MARGIN
    image = Image.new("L", (size[0] * SCALE, size[1] * SCALE), 0)
    canvas = ImageDraw.Draw(image)
    for shape, fill in [*((shape, 235) for shape in shapes), *((hole, 0) for hole in holes)]:
        canvas.polygon(
            [((MARGIN + (x + room + lean * (1 - y)) * height) * SCALE, (MARGIN + y * height) * SCALE) for x, y in shape],
            fill=fill,
        )
    return np.asarray(image.reduce(SCALE))


def caption(*rows: str, fill: int = 235, size: int = 36, notes: bool = True) -> Image.Image:
    """
    A PGS-like RGBA image of bright text with a black outline. On request without its notes, but
    with their place left empty.
    """
    font = ImageFont.load_default(size=size)
    step = round(1.3 * size)
    text = Image.new("L", (30 * size, step * len(rows) + size), 0)
    canvas = ImageDraw.Draw(text)
    for number, row in enumerate(rows):
        x, base = float(size), size + number * step
        for sign in row:
            if sign in "♪♫":
                note = draw(SINGLE if sign == "♪" else BEAMED, height=round(0.8 * size))
                ink = np.flatnonzero((note > 0).any(0))
                note = note[:, ink[0] : ink[-1] + 1]
                place = round(x) + 2, base - round(0.8 * size) - MARGIN
                if notes: text.paste(255, place, Image.fromarray(np.rint(note / 235 * 255).astype(np.uint8)))
                x += note.shape[1] + 4
            else:
                canvas.text((x, base), sign, font=font, fill=255, anchor="ls")
                x += font.getlength(sign)

    luma = text.point(lambda cover: cover * fill // 255)
    return Image.merge("RGBA", (luma, luma, luma, text.filter(ImageFilter.MaxFilter(5))))
