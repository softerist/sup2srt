"""
Music notes in an image: found by the way they are drawn, and nothing else is taken for one.
"""
import dataclasses
import time

import numpy as np
import pytest
from drawing import BEAM, BEAMED, FLAG, HEAD, MARGIN, SINGLE, STEM, box, draw, moved, oval
from PIL import Image, ImageDraw, ImageFont

from sup2srt import music_notes
from sup2srt.music_notes import MusicNote, find_music_notes

LEVELS = 70, 117, 175           # What 'ocr.py' looks at for white text;

SIZES = [20, 30, 48, 90, 200]


def _signs(image: np.ndarray) -> str:
    return "".join(note.sign for note in find_music_notes(image, LEVELS))


# -------------------------------------------------------------------------------
# What is a note;
# -------------------------------------------------------------------------------
@pytest.mark.parametrize("height", SIZES)
@pytest.mark.parametrize("lean", [0, 0.25], ids=["upright", "italic"])
@pytest.mark.parametrize(
    "parts",
    [
        SINGLE,
        [STEM, HEAD, [(0.4, 0), (0.78, 0.3), (0.72, 0.4), (0.38, 0.14)]],
        [STEM, HEAD, [(0.43, 0), (0.8, 0.18), (0.8, 0.32), (0.43, 0.22)]],
        [STEM, HEAD, FLAG, moved(FLAG, 0, 0.18)],
        [STEM, HEAD, [(0.43, 0), (0.5, 0.2), (0.78, 0.5), (0.78, 0.84), (0.64, 0.84), (0.62, 0.52), (0.43, 0.26)]],
        [box(0.39, 0, 0.43, 0.86), HEAD, FLAG],
        [box(0.31, 0, 0.43, 0.86), HEAD, FLAG],
        [STEM, oval(0.215, 0.85, 0.42, 0.4), FLAG],
        [STEM, oval(0.215, 0.88, 0.44, 0.25), FLAG],
        [STEM, oval(0.215, 0.86, 0.46, 0.25, tilt=30), FLAG],
    ],
    ids=[
        "flag", "stroke", "pennant", "two flags", "long flag", "thin stem", "thick stem", "round head", "flat head", "tilted head",
    ],
)
def test_a_note_is_found_however_it_is_drawn(parts: list, lean: float, height: int) -> None:
    assert _signs(draw(parts, height, lean)) == "♪"


@pytest.mark.parametrize("height", SIZES)
@pytest.mark.parametrize("lean", [0, 0.25], ids=["upright", "italic"])
@pytest.mark.parametrize(
    "parts",
    [
        BEAMED,
        [*BEAMED, moved(BEAM, 0, 0.2)],
        [STEM, HEAD, [(0.36, 0.2), (1.06, 0), (1.06, 0.13), (0.36, 0.33)], moved(STEM, 0.63, 0), moved(HEAD, 0.63, -0.1)],
        [STEM, HEAD, [(0.36, 0), (1.06, 0.12), (1.06, 0.25), (0.36, 0.13)], moved(STEM, 0.63, 0.12), moved(HEAD, 0.63, 0.12)],
        [STEM, HEAD, box(0.36, 0, 1.26, 0.13), moved(STEM, 0.83), moved(HEAD, 0.83)],
        [box(0.36, 0.28, 0.43, 0.86), HEAD, [(0.36, 0.28), (1.06, 0), (1.06, 0.13), (0.36, 0.41)], box(0.99, 0, 1.06, 0.76), moved(HEAD, 0.63, -0.1)],
    ],
    ids=["beam", "two beams", "rising", "falling", "far apart", "steep"],
)
def test_beamed_notes_are_found_however_they_are_drawn(parts: list, lean: float, height: int) -> None:
    assert _signs(draw(parts, height, lean)) == "♫"


NO_NOTES = {
    "no flag": [STEM, HEAD],
    "a serif for a flag": [STEM, HEAD, box(0.36, 0, 0.55, 0.05)],
    "a long arm for a flag": [STEM, HEAD, box(0.36, 0, 1.3, 0.1)],
    "a flag that only spreads beside the head": [STEM, HEAD, box(0.43, 0, 0.53, 0.05), box(0.48, 0, 0.53, 0.8), box(0.48, 0.75, 0.95, 0.82)],
    "no head": [STEM, FLAG],
    "a head at the right": [STEM, moved(HEAD, 0.38), FLAG],
    "a head under the stem": [STEM, moved(HEAD, 0.18), FLAG],
    "a flat bar for a head": [STEM, box(-0.07, 0.82, 0.43, 1), FLAG],
    "a tall block for a head": [STEM, box(0.1, 0.55, 0.43, 1), FLAG],
    "a hook for a head": [STEM, box(0, 0.68, 0.13, 1), box(0, 0.87, 0.43, 1), FLAG],
    "a notch in the head": [STEM, [(0, 0.66), (0.43, 0.66), (0.43, 1), (0, 1), (0.3, 0.83)], FLAG],
    "a slanting stroke for a head": [STEM, [(0, 0.8), (0.43, 0.58), (0.43, 0.78), (0, 1)], FLAG],
    "a head as thin as the stem": [box(0.28, 0, 0.43, 0.9), box(0.08, 0.82, 0.43, 1), FLAG],
    "a tiny head": [box(0.38, 0, 0.43, 0.93), oval(0.31, 0.93, 0.24, 0.14), [(0.43, 0), (0.6, 0.18), (0.6, 0.3), (0.43, 0.2)]],
    "a bar across the stem": [STEM, HEAD, FLAG, box(0.2, 0.15, 0.43, 0.22)],
    "a crooked stem": [
        [(0.36, 0), (0.43, 0), (0.6, 0.2), (0.36, 0.42), (0.6, 0.62), (0.43, 0.86), (0.36, 0.86), (0.52, 0.62), (0.28, 0.42), (0.52, 0.2)],
        HEAD, FLAG,
    ],
    "a second stem without a head": [STEM, HEAD, BEAM, box(0.99, 0, 1.06, 1)],
    "a second head much smaller": [STEM, HEAD, BEAM, moved(STEM, 0.63), oval(0.92, 0.88, 0.26, 0.18)],
    "a second head much larger": [STEM, oval(0.3, 0.88, 0.26, 0.18), BEAM, moved(STEM, 0.63), moved(HEAD, 0.63)],
}


@pytest.mark.parametrize("parts", NO_NOTES.values(), ids=NO_NOTES)
def test_a_shape_that_differs_in_one_part_is_no_note(parts: list) -> None:
    assert _signs(draw(parts, 60)) == ""


@pytest.mark.parametrize(("parts", "at"), [(SINGLE, 0.18), (BEAMED, 0.18), (BEAMED, 0.81)], ids=["one", "first", "second"])
def test_a_hollow_head_is_no_note(parts: list, at: float) -> None:
    assert _signs(draw(parts, 60, holes=(oval(at, 0.87, 0.22, 0.13),))) == ""


@pytest.mark.parametrize(("gap", "signs"), [(1, "♪"), (5, "")])
def test_the_head_has_to_be_at_the_stem(gap: int, signs: str) -> None:
    """
    Both are joined by a thin line here, which starts at a corner of the head.
    """
    image = np.zeros((40, 40), dtype=np.uint8)
    stem = 13 + gap
    image[26:34, 4:13] = image[4:30, stem : stem + 2] = image[4:14, stem : stem + 8] = 235
    image[29, 11:13] = 0
    image[29, 13:stem] = 235

    assert _signs(image) == signs


@pytest.mark.parametrize("lean", [-0.25, 0.6], ids=["backwards", "too far"])
def test_a_stem_that_leans_like_no_italic_is_no_note(lean: float) -> None:
    assert _signs(draw(SINGLE, 60, lean)) == ""


@pytest.mark.parametrize("size", [24, 36, 60, 110])
def test_letters_digits_and_signs_are_no_notes(size: int) -> None:
    font = ImageFont.load_default(size=size)
    image = Image.new("L", (size * 34, size * 6), 0)
    for row in range(3):
        signs = "".join(chr(code) for code in range(33 + row * 32, min(127, 65 + row * 32)))
        for column, sign in enumerate(signs):
            ImageDraw.Draw(image).text((size * (column + 0.5), size * (2 * row + 0.3)), sign, font=font, fill=235)

    assert _signs(np.asarray(image)) == ""


def _on_canvas(*placed: tuple[np.ndarray, int, int]) -> np.ndarray:
    canvas = np.zeros((220, 400), dtype=np.uint8)
    for image, top, left in placed:
        part = canvas[top : top + image.shape[0], left : left + image.shape[1]]
        np.maximum(part, image, out=part)
    return canvas


@pytest.mark.parametrize(
    ("rows", "beside", "elsewhere", "signs"),
    [
        (13, [], [], "♪"),
        (13, [20] * 6, [], "♪"),
        (13, [21] * 6, [], ""),
        (19, [60] * 6, [], ""),
        (20, [60] * 6, [], "♪"),
        (13, [9] * 4 + [21] * 3, [], ""),
        (13, [19] * 8 + [60], [], "♪"),
        (13, [], [60] * 6, "♪"),
    ],
    ids=[
        "alone", "almost as tall", "too low", "still coarse", "no longer coarse", "between low and tall letters", "beside one bracket",
        "other rows don't count",
    ],
)
def test_a_coarse_shape_much_lower_than_the_text_beside_it_is_a_letter(
    rows: int, beside: list[int], elsewhere: list[int], signs: str
) -> None:
    """
    The text is drawn as bars here. In each row they stand on the same line.
    """
    note = draw(SINGLE, rows)
    note = note[(note > LEVELS[0]).any(1)]
    assert len(note) == rows
    bars = [
        (np.full((height, 3), 235, dtype=np.uint8), base - height, 60 + 8 * number)
        for base, heights in [(100, beside), (100 - rows, elsewhere), (100 + 60, elsewhere)]
        for number, height in enumerate(heights)
    ]

    canvas = _on_canvas((note, 100 - rows, 20), *bars)

    assert "".join(note.sign for note in find_music_notes(canvas, LEVELS[:1])) == signs


# -------------------------------------------------------------------------------
# Where the notes are;
# -------------------------------------------------------------------------------
def test_a_note_comes_with_its_place_and_pixels() -> None:
    canvas = _on_canvas((draw(SINGLE), 30, 100))

    [note] = find_music_notes(canvas, LEVELS)

    rows, columns = np.nonzero(canvas > LEVELS[0])
    assert (note.top, note.bottom) == (rows.min(), rows.max() + 1)
    assert (note.left, note.right) == (columns.min(), columns.max() + 1)
    assert (note.mask == (canvas > LEVELS[0])[note.top : note.bottom, note.left : note.right]).all()


def test_notes_come_from_top_to_bottom_and_left_to_right() -> None:
    canvas = _on_canvas((draw(BEAMED), 110, 20), (draw(SINGLE), 110, 200), (draw(SINGLE), 10, 250), (draw(BEAMED), 10, 100))

    found = find_music_notes(canvas, LEVELS)

    assert "".join(note.sign for note in found) == "♫♪♫♪"
    assert [note.left > 150 for note in found] == [False, True, False, True]


def test_a_faint_stem_shows_at_a_low_level_only() -> None:
    faint = np.maximum(draw([HEAD, FLAG]), draw([STEM]) // 2)

    assert [note.sign for note in find_music_notes(faint, LEVELS)] == ["♪"]
    assert find_music_notes(faint, LEVELS[1:]) == []


def test_a_grey_outline_hides_a_note_at_a_low_level_only() -> None:
    glued = draw(SINGLE)
    glued = np.maximum(glued, np.uint8(100) * (np.arange(len(glued)) > 40)[:, None])

    assert [note.sign for note in find_music_notes(glued, LEVELS)] == ["♪"]
    assert find_music_notes(glued, LEVELS[:1]) == []


def test_ink_as_dark_as_the_level_does_not_count() -> None:
    assert len(find_music_notes(draw(SINGLE), [234])) == 1
    assert find_music_notes(draw(SINGLE), [235]) == []


def test_only_what_lies_inside_the_box_of_a_shape_is_a_loose_part_of_it() -> None:
    ink = np.zeros((60, 60), dtype=bool)
    for at in range(10, 50): ink[at, at : at + 2] = True
    ink[15:18, 35:38] = ink[40:42, 14:20] = True
    expected = ink[10:50, 10:51].copy()
    ink[5:15, 30] = ink[20, 46:56] = ink[45:55, 25] = ink[35, 5:15] = True

    shapes = music_notes._Shapes.of(ink)
    [number] = [number for number in range(len(shapes.first)) if (shapes.top[number], shapes.left[number]) == (10, 10)]

    assert (shapes.draw(number, with_loose_parts=True) == expected).all()


def test_loose_ink_inside_the_box_of_a_note_belongs_to_it() -> None:
    canvas = _on_canvas((draw([*SINGLE, box(0.6, 0.7, 0.7, 0.8)]), 30, 100), (draw([box(0, 0, 0.1, 0.1)]), 30, 200))

    [note] = find_music_notes(canvas, LEVELS)

    assert note.right < 200
    assert (note.mask == (canvas > LEVELS[0])[note.top : note.bottom, note.left : note.right]).all()


# -------------------------------------------------------------------------------
# Any image is safe to look at;
# -------------------------------------------------------------------------------
@pytest.mark.parametrize("image", [np.zeros((0, 0)), np.zeros((30, 40)), np.full((30, 40), 255.0)], ids=["nothing", "black", "white"])
def test_an_image_without_shapes_has_no_notes(image: np.ndarray) -> None:
    assert find_music_notes(image, LEVELS) == []


@pytest.mark.parametrize(
    ("limit", "value"), [("MIN_HEIGHT", 60), ("MIN_HEAD", (30, 4)), ("MIN_HEAD", (3, 30)), ("MAX_RUNS", 100), ("MAX_SHAPES", 1)]
)
def test_shapes_beyond_a_limit_are_left_alone(monkeypatch: pytest.MonkeyPatch, limit: str, value: object) -> None:
    canvas = _on_canvas((draw(SINGLE), 10, 10), (draw(SINGLE), 10, 200))
    assert _signs(canvas) == "♪♪"

    monkeypatch.setattr(music_notes, limit, value)

    assert _signs(canvas) == ""


def test_shapes_at_a_limit_are_still_read(monkeypatch: pytest.MonkeyPatch) -> None:
    canvas = _on_canvas((draw(SINGLE), 10, 10), (draw(SINGLE), 10, 200))
    shapes = music_notes._Shapes.of(canvas > LEVELS[0])
    monkeypatch.setattr(music_notes, "MAX_RUNS", len(shapes.rows))
    monkeypatch.setattr(music_notes, "MAX_SHAPES", len(shapes.first))

    assert len(shapes.first) == 2
    assert len(find_music_notes(canvas, LEVELS[:1])) == 2


@pytest.mark.parametrize(
    ("size", "looked_at"), [((12, 4), 1), ((11, 4), 0), ((13, 4), 0), ((12, 24), 1), ((12, 25), 0)]
)
def test_only_shapes_with_the_proportions_of_a_note_are_looked_at(size: tuple[int, int], looked_at: int) -> None:
    assert len(music_notes._Shapes.of(np.ones(size, dtype=bool)).like_a_note()) == looked_at


def test_most_letters_are_sorted_out_at_a_glance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(music_notes, "_straight", None)
    image = Image.new("L", (600, 60), 0)
    ImageDraw.Draw(image).text((5, 5), "BDEFHKLMNPRbhk", font=ImageFont.load_default(size=40), fill=235)

    assert _signs(np.asarray(image)) == ""


def test_a_tall_shape_is_connected_in_a_few_steps() -> None:
    """
    One row per step would take a minute here.
    """
    started = time.process_time()

    shapes = music_notes._Shapes.of(np.ones((40_000, 3), dtype=bool))

    assert shapes.bottom.tolist() == [40_000]
    assert time.process_time() - started < 2


def test_a_shape_with_an_empty_row_has_no_stem() -> None:
    mask = draw(SINGLE) > 117
    mask = mask[mask.any(1)][:, mask.any(0)]
    assert music_notes._find_stalk(mask, starts=20)

    mask[25] = False

    assert music_notes._find_stalk(mask, starts=20) is None


def test_bulk_is_measured_on_solid_ink_only() -> None:
    """
    A single missing pixel in the middle of 5 x 9 leaves room for a square of 4 pixels beside it.
    """
    stalk = music_notes._find_stalk(draw(SINGLE)[MARGIN : MARGIN + 48] > 117, starts=20)
    head = np.ones((5, 9), dtype=bool)
    assert dataclasses.replace(stalk, head=head, stem=2.0).bulk == 2.5

    head[2, 4] = False

    assert dataclasses.replace(stalk, head=head, stem=2.0).bulk == 2


def test_a_large_shape_is_measured_on_a_reduced_copy() -> None:
    large = draw(SINGLE, 300) > 117
    small = music_notes._reduce(large)

    assert 0.4 * music_notes.MAX_MEASURED_HEIGHT < len(small) <= music_notes.MAX_MEASURED_HEIGHT
    assert small.any(0)[[0, -1]].all() and small.any(1)[[0, -1]].all()
    assert music_notes._read(large[:, large.any(0)]) == "♪"

    hairlines = np.eye(300, dtype=bool)
    assert not music_notes._reduce(hairlines).any()
    assert music_notes._read(hairlines) is None


def _flood_fill(ink: np.ndarray) -> set[frozenset]:
    """
    The connected shapes, found one pixel after the other.
    """
    left, shapes = {(int(row), int(column)) for row, column in np.argwhere(ink)}, set()
    while left:
        shape, edge = set(), [left.pop()]
        while edge:
            row, column = edge.pop()
            shape.add((row, column))
            near = {(row + y, column + x) for y in (-1, 0, 1) for x in (-1, 0, 1)} & left
            left -= near
            edge.extend(near)
        shapes.add(frozenset(shape))
    return shapes


@pytest.mark.parametrize("density", [0.02, 0.2, 0.4, 0.6, 0.95])
def test_shapes_are_what_touches_also_diagonally(density: float) -> None:
    ink = np.random.default_rng(7).random((60, 80)) < density
    shapes = music_notes._Shapes.of(ink)

    found = set()
    for number in range(len(shapes.first)):
        top, left = int(shapes.top[number]), int(shapes.left[number])
        mask = shapes.draw(number)
        assert mask.shape == (shapes.bottom[number] - top, shapes.right[number] - left)
        found.add(frozenset((int(row) + top, int(column) + left) for row, column in np.argwhere(mask)))

    assert found == _flood_fill(ink)


def test_every_shape_can_be_measured() -> None:
    """
    Ragged stalks with random parts reach all the odd cases: no stem, a stem to the last row, ...
    """
    random = np.random.default_rng(11)
    seen = set()
    with np.errstate(all="raise"):
        for _ in range(4000):
            height, width = random.integers(12, 40, 2)
            mask = random.random((height, width)) < random.choice([0, 0.02, 0.3])
            stem = random.integers(0, width)
            mask[:, stem : stem + random.integers(1, 4)] = True
            for _ in range(random.integers(0, 4)):
                top, left = random.integers(0, height), random.integers(0, width)
                mask[top : top + random.integers(1, 12), left : left + random.integers(1, 20)] = True
            shapes = music_notes._Shapes.of(mask)
            seen |= {music_notes._read(shapes.draw(number)) for number in range(len(shapes.first))}

    assert seen <= {None, "♪", "♫"}


def test_boxes_that_only_touch_do_not_overlap() -> None:
    mask = np.ones((10, 10), dtype=bool)
    note = MusicNote("♪", 0, 0, mask)

    for left, top, overlap in [(9, 9, True), (9, -9, True), (10, 0, False), (0, 10, False)]:
        other = MusicNote("♪", left, top, mask)
        assert music_notes._overlap(note, other) == music_notes._overlap(other, note) == overlap
