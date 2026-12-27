"""
music_notes.py - Music Notes in PGS Subtitle Images
License: MIT
Description: Finds the signs ♪ and ♫ in a subtitle image by the way they are drawn.
============================================================

Subtitles mark songs with music notes, but Tesseract's language models have no note in
their character list. Tesseract therefore always answers with some other sign (J, ~, S, £,
...), and which one depends on the font. That can't be repaired in the text afterwards,
because a real J looks the same there. In the image the two differ, because nearly every
font draws a note in the same way:

    - a straight stem,
    - one solid, rounded head at the left of its lower end,
    - a flag at the right of its upper end (♪), or a beam to a second stem and head (♫),
    - nothing else,
    - and about as tall as the text beside it.

That description is all this module knows. Its limits are relative to the note's own head or
height, or to the letters beside it, so the font, size, weight and slant don't matter.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

SINGLE_NOTE = "♪"
BEAMED_NOTES = "♫"

# A smaller shape has too few pixels to tell a note from a letter.
MIN_HEIGHT = 12
MIN_HEAD = (3, 4)               # rows, columns

# Taller shapes are measured on a reduced copy, so that the work per shape has a limit.
MAX_MEASURED_HEIGHT = 64

# An image with more ink runs or shapes than this is noise or a picture, not a caption.
MAX_RUNS = 100_000
MAX_SHAPES = 500

# With fewer rows than this, a small letter or an asterisk can look like a note. What gives it
# away is its height: less than this share of the taller letters beside it.
COARSE_HEIGHT = 20
SMALL_LETTER = 0.65

# The description above in numbers: the lowest and highest value of each measure of a '_Stalk'.
# Letters come close to some of them, but not to all at once. The limits were set between the
# notes and the letters nearest to them in some 430 fonts.
ANY = float("inf")
HEAD_ON_STEM = {
    "aspect": (0.45, 1.15),
    "filled": (0.6, 1),
    "gapless": (0.9, 1),
    "outside": (0.48, 1.2),
    "slant": (-0.08, 0.4),
    "bulk": (1.4, ANY),
}
FLAG = {
    "share": (0.16, ANY),
    "reach": (0.37, 1.6),
    "beside": (0, 0.15),
    "strays": (0, 0.05),
}

# The second head of a ♫ is about as large as the first one;
HEAD_SIZES = (0.5, 2.0)


@dataclass(frozen=True)
class MusicNote:
    """
    A note in an image: its sign, its position, and which pixels of its box belong to it.
    """
    sign: str
    left: int
    top: int
    mask: np.ndarray

    @property
    def right(self) -> int:
        return self.left + self.mask.shape[1]

    @property
    def bottom(self) -> int:
        return self.top + self.mask.shape[0]


# -------------------------------------------------------------------------------
# Main Entry Point;
# -------------------------------------------------------------------------------
def find_music_notes(luma: np.ndarray, levels: Iterable[float]) -> list[MusicNote]:
    """
    The music notes in a subtitle image, from top to bottom and left to right.

    :param luma:    Greyscale image, bright text on black
    :param levels:  What counts as ink: pixels brighter than this. A note may be found at any
                    of the levels, and then has every pixel that is ink at that level.
    """
    notes: list[MusicNote] = []
    for level in levels:
        shapes = _Shapes.of(luma > level)
        for number in shapes.like_a_note():
            sign = _read(shapes.draw(number))
            if not sign or shapes.is_small_letter(number): continue
            found = MusicNote(
                sign, int(shapes.left[number]), int(shapes.top[number]), shapes.draw(number, with_loose_parts=True)
            )
            if not any(_overlap(found, note) for note in notes): notes.append(found)

    return sorted(notes, key=lambda note: (note.top, note.left))


def _overlap(one: MusicNote, two: MusicNote) -> bool:
    return (
        one.left < two.right and two.left < one.right and one.top < two.bottom and two.top < one.bottom
    )


# -------------------------------------------------------------------------------
# 1. The connected shapes of an image;
# -------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Shapes:
    """
    The runs of ink of an image, shape by shape, and the box around each shape.
    """
    rows: np.ndarray        # Each run's row, start and end;
    starts: np.ndarray
    ends: np.ndarray
    first: np.ndarray       # Each shape's first run and the one after its last;
    last: np.ndarray
    left: np.ndarray        # Each shape's box;
    top: np.ndarray
    right: np.ndarray
    bottom: np.ndarray

    @classmethod
    def of(cls, ink: np.ndarray) -> _Shapes:
        padded = np.zeros((ink.shape[0], ink.shape[1] + 2), dtype=np.int8)
        padded[:, 1:-1] = ink
        steps = np.diff(padded, axis=1)
        rows, starts = np.nonzero(steps == 1)
        ends = np.nonzero(steps == -1)[1]
        if not 0 < len(rows) <= MAX_RUNS: return cls(*[np.zeros(0, dtype=np.int64)] * 9)

        label = _connect(rows, starts, ends, ink.shape[1])
        order = np.argsort(label, kind="stable")
        rows, starts, ends = rows[order], starts[order], ends[order]
        first = np.flatnonzero(np.diff(label[order], prepend=-1))
        last = np.append(first[1:], len(order))
        return cls(
            rows, starts, ends, first, last,
            left=np.minimum.reduceat(starts, first), top=rows[first],
            right=np.maximum.reduceat(ends, first), bottom=rows[last - 1] + 1,
        )

    def like_a_note(self) -> list[int]:
        """
        The shapes whose box could hold a note, none if there are far too many of them.
        """
        tall, wide = self.bottom - self.top, self.right - self.left
        likely = np.flatnonzero((tall >= MIN_HEIGHT) & (3 * wide >= tall) & (wide <= 2 * tall))
        return likely.tolist() if len(likely) <= MAX_SHAPES else []

    def is_small_letter(self, number: int) -> bool:
        """
        Whether a coarsely drawn shape is too small beside the text around it to be a note.
        """
        tall = self.bottom - self.top
        if tall[number] >= COARSE_HEIGHT: return False

        middle = (self.top[number] + self.bottom[number]) // 2
        beside = tall[(self.top <= middle) & (middle < self.bottom)]
        return bool(tall[number] < SMALL_LETTER * np.percentile(beside, 80))

    def draw(self, number: int, with_loose_parts: bool = False) -> np.ndarray:
        """
        The pixels of a shape, and on request those of all shapes that lie inside its box.
        """
        left, top, right, bottom = (
            int(side[number]) for side in (self.left, self.top, self.right, self.bottom)
        )
        numbers = [number]
        if with_loose_parts:
            inside = (self.left >= left) & (self.top >= top) & (self.right <= right) & (self.bottom <= bottom)
            numbers = np.flatnonzero(inside).tolist()

        steps = np.zeros((bottom - top, right - left + 1), dtype=np.int8)
        for part in numbers:
            runs = slice(self.first[part], self.last[part])
            steps[self.rows[runs] - top, self.starts[runs] - left] += 1
            steps[self.rows[runs] - top, self.ends[runs] - left] -= 1
        return steps.cumsum(1)[:, :-1] > 0


def _connect(rows: np.ndarray, starts: np.ndarray, ends: np.ndarray, width: int) -> np.ndarray:
    """
    One label per connected shape for the runs of ink, which come in reading order.
    """
    # The runs of the row above that touch run i, also diagonally, are first[i] to last[i] - 1;
    span = width + 2
    first = np.searchsorted(rows * span + ends, (rows - 1) * span + starts)
    last = np.searchsorted(rows * span + starts, (rows - 1) * span + ends, side="right")
    count = np.maximum(last - first, 0)
    below = np.repeat(np.arange(len(rows)), count)
    above = np.arange(len(below)) + np.repeat(first - count.cumsum() + count, count)

    # Every round hangs each shape under a touching one with a lower label, so few are needed;
    label = np.arange(len(rows))
    while (label[below] != label[above]).any():
        one, two = label[below], label[above]
        lower = np.minimum(one, two)
        np.minimum.at(label, one, lower)
        np.minimum.at(label, two, lower)
        label = label[label]

    return label


# -------------------------------------------------------------------------------
# 2. Is this shape a note?;
# -------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Stalk:
    """
    A straight stem with a head at the left of its lower end, and how it is drawn.
    """
    first: int              # The stem's first row;
    joint: int              # The head's first row;
    head: np.ndarray        # The head's pixels;
    stem: float             # The stem's thickness;
    share: float            # The head's height / height of the shape;
    slant: float            # How many columns the stem moves to the right per row upwards;
    outside: float          # Share of the head's width that is left of the stem, 1 and more next to it;
    side: np.ndarray        # Where each row's first ink ends, or the stem's right side;
    reach: float            # How far other ink reaches to the right of the stem / the head's width;
    beside: float           # The same to the left of the stem, above the head;
    strays: float           # Ink below the head's middle that isn't part of it / the head's ink;

    @property
    def aspect(self) -> float:
        """
        The head's height / its width.
        """
        return self.head.shape[0] / self.head.shape[1]

    @property
    def filled(self) -> float:
        """
        How much of the head's box is ink: 0.79 for an ellipse, less for a tilted one.
        """
        return float(self.head.mean())

    @property
    def gapless(self) -> float:
        """
        How much of the head is ink when the gaps in its rows and columns are filled: all of it
        for an ellipse, however tilted, but not for a bowl like that of a d or a hook like a J.
        """
        filled = _fill_rows(self.head) | _fill_rows(self.head.T).T
        return float(self.head.sum() / filled.sum())

    @property
    def bulk(self) -> float:
        """
        The side of the largest solid square in the head / the stem's thickness. The end of a
        letter's stroke is as thick as the stroke, a note's head is much thicker than the stem.
        """
        total = np.pad(self.head, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        side = 1
        while side < min(self.head.shape):
            n = side + 1
            ink = total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n]
            if ink.max() < n * n: break
            side = n
        return side / self.stem

    def fits(self, limits: dict[str, tuple[float, float]]) -> bool:
        return all(low <= getattr(self, name) <= high for name, (low, high) in limits.items())


def _read(mask: np.ndarray) -> str | None:
    """
    The note that a shape shows, None for everything else.
    """
    mask = _reduce(mask)
    note = _find_stalk(mask, starts=int(0.45 * len(mask)))
    if note is None or not note.fits(HEAD_ON_STEM): return None

    second = _find_second_stalk(mask, note)
    if second and second.fits(HEAD_ON_STEM):
        if HEAD_SIZES[0] <= second.head.size / note.head.size <= HEAD_SIZES[1]: return BEAMED_NOTES

    return SINGLE_NOTE if note.fits(FLAG) else None


def _reduce(mask: np.ndarray) -> np.ndarray:
    """
    The same shape at a height that is quick to measure.
    """
    factor = -(-len(mask) // MAX_MEASURED_HEIGHT)
    if factor == 1: return mask

    height, width = -(-mask.shape[0] // factor), -(-mask.shape[1] // factor)
    padded = np.zeros((height * factor, width * factor))
    padded[: mask.shape[0], : mask.shape[1]] = mask
    small = padded.reshape(height, factor, width, factor).mean((1, 3)) >= 0.5
    rows, columns = np.flatnonzero(small.any(1)), np.flatnonzero(small.any(0))
    if not len(rows): return np.zeros((1, 1), dtype=bool)
    return small[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]


def _find_stalk(mask: np.ndarray, starts: int) -> _Stalk | None:
    """
    The stem that starts in the first rows of a shape and its head, None if there is no such thing.
    """
    if not mask.any(1).all(): return None
    height, width = mask.shape
    left = mask.argmax(1)                                   # Where each row's ink starts;
    lowest = int(left.argmin())                             # The head's leftmost point;
    if left[: height // 4 + 1].min() < 2: return None       # Most letters, seen at a glance;

    # The stem is the longest straight stretch of the left outline above that point;
    first, joint, start, slope = _straight(left[: lowest + 1], starts)
    line = start + slope * np.arange(height)

    # The head is what sticks out to the left below it;
    sticks_out = left[joint:] < line[joint:] + 1
    bottom = height if sticks_out.all() else joint + int(sticks_out.argmin())
    turn = _first_gap(mask, left)
    wide = int(turn[joint:bottom].max(initial=0))
    if bottom - joint < MIN_HEAD[0] or wide < MIN_HEAD[1]: return None

    head = mask[joint:bottom, :wide]
    stem = float(np.percentile((turn - left)[first:joint], 25))
    side = line + stem
    ends = width - mask[:, ::-1].argmax(1)                  # Where each row's ink ends;
    middle = (joint + bottom) // 2
    return _Stalk(
        first, joint, head, stem,
        share=len(head) / height,
        slant=-slope,
        outside=float(line[joint - 1]) / wide,
        side=np.maximum(side, turn),
        reach=float((ends - side)[:joint].max()) / wide,
        beside=max(0.0, float((line - left)[:joint].max())) / wide,
        strays=float((mask[middle:].sum() - mask[middle:bottom, : wide + 1].sum()) / head.sum()),
    )


def _fill_rows(mask: np.ndarray) -> np.ndarray:
    """
    Each row filled from its first to its last ink.
    """
    return np.logical_or.accumulate(mask, 1) & np.logical_or.accumulate(mask[:, ::-1], 1)[:, ::-1]


def _first_gap(mask: np.ndarray, left: np.ndarray) -> np.ndarray:
    """
    Where the first run of ink of each row ends.
    """
    gap = ~mask & (np.arange(mask.shape[1]) >= left[:, None])
    return np.where(gap.any(1), gap.argmax(1), mask.shape[1])


def _straight(line: np.ndarray, starts: int) -> tuple[int, int, float, float]:
    """
    The longest stretch of points that a straight line follows to within a pixel, among those
    that start early.

    :return: First row and end of the stretch, the line's value at row 0 and its slope
    """
    best = (0, 0, 0.0, 0.0)
    for first in range(max(1, starts)):
        points = line[first:]
        if len(points) <= best[1] - best[0]: break

        # The least-squares line through the first 1, 2, 3, ... points, all at once;
        at, count = np.arange(len(points)), np.arange(1, len(points) + 1)
        x, y, xx, xy = at.cumsum(), points.cumsum(), (at * at).cumsum(), (at * points).cumsum()
        slope = (count * xy - x * y) / np.maximum(count * xx - x * x, 1)
        start = (y - slope * x) / count
        distance = np.abs(points - start[:, None] - slope[:, None] * at)
        fits = np.where(at <= at[:, None], distance, 0).max(1) <= 1
        end = int(np.flatnonzero(fits)[-1])
        if end + 1 > best[1] - best[0]:
            best = (first, first + end + 1, float(start[end] - slope[end] * first), float(slope[end]))

    return best


def _find_second_stalk(mask: np.ndarray, note: _Stalk) -> _Stalk | None:
    """
    The second stem and head of a ♫: what is left of the shape without its first note and the beam.
    """
    beyond = mask & (np.arange(mask.shape[1]) >= note.side[:, None])

    # Below the beam the space between the two stems is as wide as it gets;
    space = np.where(beyond.any(1), beyond.argmax(1) - note.side, 0)[note.first : note.joint]
    clear = space >= 0.85 * space.max() - 1
    end = int(np.flatnonzero(clear)[-1])
    beam = note.first + (0 if clear[:end].all() else int(np.flatnonzero(~clear[:end])[-1]) + 1)

    bottom = note.joint + len(note.head)
    rest = np.concatenate((beyond[beam:bottom], mask[bottom:]))
    rows, columns = np.flatnonzero(rest.any(1)), np.flatnonzero(rest.any(0))
    if not len(rows): return None
    rest = rest[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    return _find_stalk(rest, starts=len(rest) // 4)
