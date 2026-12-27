"""
Captions with music notes: Tesseract reads the text without them, and they are put back where they stood.
"""
import shutil

import numpy as np
import pytesseract
import pytest
from drawing import FLAG, HEAD, STEM, caption, draw
from PIL import Image

from sup2srt import ocr
from sup2srt.music_notes import MusicNote
from sup2srt.sup_decoder import DecodedImage

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs the tesseract binary")


def _read(image: Image.Image, **options: object) -> str:
    return ocr.ocr_image(DecodedImage(image=image, x=0, y=0, pts_ms=0.0, object_id=0), **options).text


class _FakeTesseract:
    """
    Keeps what it is given. Answers with a page that has the given rows: (top, bottom, text), one
    column of ten pixels per character.
    """
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *rows: tuple[int, int, str], kind: str = "ocr_line") -> None:
        self.rows, self.kind = rows, kind
        self.images: list[np.ndarray] = []
        self.configs: list[str] = []
        monkeypatch.setattr(pytesseract, "image_to_string", self.read_text)
        monkeypatch.setattr(pytesseract, "image_to_pdf_or_hocr", self.read_page)

    def read_text(self, image: Image.Image, config: str) -> str:
        self.images.append(np.asarray(image))
        self.configs.append(config)
        return "text"

    def read_page(self, image: Image.Image, config: str, extension: str) -> bytes:
        assert extension == "hocr"
        self.images.append(np.asarray(image))
        self.configs.append(config)
        page = ""
        for top, bottom, text in self.rows:
            page += f"<span class='{self.kind}' title='bbox 0 {top} 900 {bottom}; baseline 0 0'>"
            for start, word in ((text.index(word), word) for word in text.split()):
                page += f"<span class='ocrx_word' title='bbox 0 {top} 900 {bottom}; x_wconf 90'>"
                for at, sign in enumerate(word, start):
                    page += f"<span class='ocrx_cinfo' title='x_bboxes {at * 10} {top} {at * 10 + 10} {bottom}; x_conf 99'>{sign}</span>"
                page += "</span>"
            page += "</span>"
        return f"<?xml version='1.0' encoding='UTF-8'?><html><body><p>{page}</p></body></html>".encode()


# -------------------------------------------------------------------------------
# What Tesseract gets to see;
# -------------------------------------------------------------------------------
@pytest.mark.parametrize("fill", [144, 235])
def test_a_caption_without_notes_is_read_as_before(monkeypatch: pytest.MonkeyPatch, fill: int) -> None:
    tesseract = _FakeTesseract(monkeypatch)
    image = caption("J She walks along J", "~ the river ~", fill=fill)

    assert _read(image, lang="deu", psm=7) == "text"

    assert [seen.tobytes() for seen in tesseract.images] == [ocr.preprocess(image).tobytes()]
    assert tesseract.configs == ["--oem 3 --psm 7 -l deu"]


@pytest.mark.parametrize("fill", [144, 235])
@pytest.mark.parametrize("rows", [("♪ She walks along ♪",), ("♫ She walks", "along the river ♫"), ("♪", "She walks", "♪♪")])
def test_tesseract_gets_the_caption_without_its_notes(
        monkeypatch: pytest.MonkeyPatch, rows: tuple[str, ...], fill: int
) -> None:
    tesseract = _FakeTesseract(monkeypatch)

    _read(caption(*rows, fill=fill), lang="deu", psm=7)

    without = ocr.preprocess(caption(*rows, fill=fill, notes=False))
    assert [seen.tobytes() for seen in tesseract.images] == [without.tobytes()]
    assert tesseract.configs == ["--oem 3 --psm 7 -l deu -c hocr_char_boxes=1"]


def test_only_the_pixels_of_a_note_are_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A slanted letter can reach into the box of the note next to it.
    """
    tesseract = _FakeTesseract(monkeypatch)
    monkeypatch.setattr(ocr, "_find_notes", lambda image: [MusicNote("♪", 40, 5, np.eye(30, dtype=bool))])

    _read(Image.new("RGBA", (100, 40), (255, 255, 255, 255)), upscale=1.0)

    left = np.zeros((40, 100), dtype=np.uint8)
    left[range(5, 35), range(40, 70)] = 255
    assert [seen.tobytes() for seen in tesseract.images] == [ocr._enlarge(Image.fromarray(left), 1.0).tobytes()]


@pytest.mark.parametrize("rows", [("♪",), ("♪ ♫ ♪",), ("♪", "♪")])
def test_notes_alone_are_not_sent_to_tesseract(monkeypatch: pytest.MonkeyPatch, rows: tuple[str, ...]) -> None:
    tesseract = _FakeTesseract(monkeypatch)

    assert _read(caption(*rows)) == "\n".join(rows)
    assert tesseract.images == []


@pytest.mark.parametrize("fill", [144, 235])
@pytest.mark.parametrize(
    ("stem", "outline"), [(0.4, 0.0), (0.7, 0.4), (1.0, 0.6)], ids=["faint stem", "grey outline", "bright outline"]
)
def test_notes_are_looked_for_at_shares_of_the_text_brightness(stem: float, outline: float, fill: int) -> None:
    cover = np.maximum(draw([HEAD, FLAG]), draw([STEM]) * stem) / 235
    luma = np.rint(np.maximum(cover, outline * (np.arange(len(cover)) > 40)[:, None]) * fill).astype(np.uint8)
    image = Image.fromarray(np.dstack([luma, luma, luma, np.full_like(luma, 255)]), "RGBA")

    assert [note.sign for note in ocr._find_notes(image)] == ["♪"]


@pytest.mark.parametrize("fill", [0, 40])
def test_an_image_without_readable_text_has_no_notes(fill: int) -> None:
    assert ocr._find_notes(caption("♪ She walks ♪", fill=fill)) == []


def _picture(*boxes: tuple[int, int, int, int], size: tuple[int, int] = (90, 400)) -> np.ndarray:
    """
    Ink in some boxes: (top, bottom, left, right).
    """
    ink = np.zeros(size, dtype=bool)
    for top, bottom, left, right in boxes: ink[top:bottom, left:right] = True
    return ink


def _note(top: int, left: int, height: int = 30, width: int = 20) -> MusicNote:
    return MusicNote("♪", left, top, np.ones((height, width), dtype=bool))


def _columns(ink: np.ndarray) -> list[int]:
    """
    Where each stretch of columns with ink starts and ends.
    """
    return np.flatnonzero(np.diff(ink.any(0), prepend=False, append=False)).tolist()


@pytest.mark.parametrize(
    ("left", "right", "gap"),
    [(8, 8, 8), (8, 60, 8), (60, 8, 8), (0, 8, 5), (8, 1, 5), (0, 0, 5)],
    ids=["a space each", "far after", "far before", "touches the word before", "bracket after", "touches both"],
)
def test_a_note_leaves_the_gap_that_would_be_there_without_it(left: int, right: int, gap: int) -> None:
    """
    Words next to a wide gap are read as one, and signs are read into the gap itself.
    """
    after = 50 + left + 20 + right
    ink = _picture((5, 38, 10, 50), (5, 35, after, after + 40), (45, 80, 0, 300))

    closed, [place] = ocr._close_gaps(ink, [_note(6, 50 + left, height=28)])

    assert _columns(closed[:40]) == [10, 50, 50 + gap, 90 + gap]
    assert place == 50 + gap / 2
    assert (closed[40:] == ink[40:]).all()


@pytest.mark.parametrize("beyond", [(5, 35, 10, 50), (5, 35, 200, 240)], ids=["before", "after"])
def test_a_note_at_the_end_of_a_row_leaves_no_gap(beyond: tuple[int, int, int, int]) -> None:
    ink = _picture(beyond, (45, 80, 0, 300))

    closed, places = ocr._close_gaps(ink, [_note(6, 100)])

    assert (closed == ink).all()
    assert places == [110]


def test_a_space_in_another_row_is_no_gap_of_the_note() -> None:
    """
    The rows are so close that no empty line separates them, and a note stands below a space.
    """
    ink = _picture((0, 32, 10, 100), (0, 32, 112, 200), (30, 60, 130, 190))

    closed, _ = ocr._close_gaps(ink, [_note(30, 90)])

    assert (closed == ink).all()


def test_the_place_of_a_note_moves_with_the_text() -> None:
    """
    The gaps left of a note were closed too, so its place is not where it was drawn.
    """
    ink = _picture(*((5, 35, left, left + 1) for left in (0, 100, 200, 300)), (50, 80, 390, 391))
    notes = [_note(5, 40), _note(5, 140), _note(5, 240), _note(50, 340)]

    closed, places = ocr._close_gaps(ink, notes)

    assert np.flatnonzero(closed[5]).tolist() == [0, 40, 80, 120]
    assert places == [1 + 39 / 2, 41 + 39 / 2, 81 + 39 / 2, 350]
    assert np.flatnonzero(closed[50]).tolist() == [390]


def test_tesseract_gets_the_caption_with_its_gaps_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    tesseract = _FakeTesseract(monkeypatch)
    image = caption("Even ♪ here", "the sun is low tonight")

    _read(image)

    ink = np.asarray(ocr._rgba_to_binary(caption("Even ♪ here", "the sun is low tonight", notes=False))) == 0
    closed, _ = ocr._close_gaps(ink, ocr._find_notes(image))
    assert (closed != ink).any()
    expected = ocr._enlarge(Image.fromarray(np.where(closed, 0, 255).astype(np.uint8)), ocr.UPSCALE_FACTOR)
    assert [seen.tobytes() for seen in tesseract.images] == [expected.tobytes()]


# -------------------------------------------------------------------------------
# Where the notes are put back;
# -------------------------------------------------------------------------------
def _row(text: str) -> ocr._Row:
    """
    A row as it stands in an image, one column of ten pixels per character.
    """
    row = ocr._Row(0, 30)
    for at, sign in enumerate(text):
        if sign in "♪♫":
            row.notes.append((at * 10 + 5, MusicNote(sign, at * 10, 0, np.ones((30, 10), dtype=bool))))
        elif sign != " ":
            space = " " * (at == 0 or text[at - 1] in " ♪♫")
            row.characters.append((at * 10, at * 10 + 10, space + sign))
    return row


@pytest.mark.parametrize(
    "text",
    [
        "♪ She walks along ♪", "♪ She walks along", "She walks along ♪", "♫ She walks ♪", "♪", "♫♫",
        "She ♪ walks ♫ along", "- ♪ She walks ♪", "ANNA: ♪ She walks ♪", "♪ She walks ♪ (sighs)",
        "[♪]", "♪ She walks! ♪ - Where?", "♪ She walks (♪) ♪", *(f"{a}♪ She walks ♪{b}" for a, b in ["()", "[]", "{}", '""', "''", "“”", "‘’", "«»"]),
    ],
)
def test_notes_are_put_back_where_they_stood(text: str) -> None:
    row = _row(text)
    row.notes.reverse()

    assert row.write() == text


@pytest.mark.parametrize(
    ("drawn", "text"),
    [
        ("♪She walks♪", "♪ She walks ♪"), ("♪  She walks  ♪", "♪ She walks ♪"), ("♪   ♪", "♪ ♪"),
        ("( ♪ She walks ♪ )", "(♪ She walks ♪)"), ("-♪ She walks", "- ♪ She walks"), ("♪...♪", "♪ ... ♪"),
    ],
)
def test_the_spaces_around_notes_follow_one_rule(drawn: str, text: str) -> None:
    assert _row(drawn).write() == text


@pytest.mark.parametrize(
    ("place", "text"), [(-5, "♪ (walks)"), (3, "(♪ walks)"), (58, "(walks ♪)"), (69, "(walks ♪)"), (71, "(walks) ♪")]
)
def test_a_note_stands_at_the_nearest_border_inside_a_row(place: float, text: str) -> None:
    """
    Tesseract's box for a closing bracket can start too early, and then covers the note's place.
    """
    row = ocr._Row(0, 30, notes=[(place, _note(0, 0))])
    row.characters = [(10 * at, 10 * at + 10, sign) for at, sign in enumerate("(walk")] + [(50, 58, "s"), (52, 70, ")")]

    assert row.write() == text


@pytest.mark.parametrize(("characters", "text"), [([], "♪"), ([(0, 50, "O")], "O ♪")], ids=["nothing", "one sign"])
def test_a_note_is_kept_when_tesseract_reads_almost_nothing(characters: list, text: str) -> None:
    assert ocr._Row(0, 30, characters, [(25, _note(0, 15))]).write() == text


@pytest.mark.parametrize("kind", ["ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"])
@pytest.mark.parametrize("upscale", [1.0, 2.0])
def test_a_note_joins_the_row_beside_it_or_gets_its_own(
        monkeypatch: pytest.MonkeyPatch, upscale: float, kind: str
) -> None:
    """
    The box of the first row reaches down over the second, and the row of dots is low.
    """
    rows = (100, 200, "She walks"), (140, 200, "along"), (230, 236, "...")
    _FakeTesseract(monkeypatch, *((round(top * upscale / 2), round(bottom * upscale / 2), text) for top, bottom, text in rows), kind=kind)
    notes = [_note(0, 20), _note(50, 250), _note(52, 0), _note(70, 280), _note(95, 200), _note(150, 0), _note(152, 60)]
    monkeypatch.setattr(ocr, "_find_notes", lambda image: notes)
    monkeypatch.setattr(ocr, "_close_gaps", lambda ink, notes: (ink, [note.left for note in notes]))
    image = Image.new("RGBA", (300, 200), (255, 255, 255, 255))

    assert _read(image, upscale=upscale) == "♪\n♪ She walks ♪\nalong ♪\n... ♪\n♪ ♪"


# -------------------------------------------------------------------------------
# Errors;
# -------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [("She walks",), ("♪ She walks ♪",)], ids=["text", "notes"])
@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (pytesseract.TesseractNotFoundError(), ocr.TesseractNotFoundError),
        (pytesseract.TesseractError(1, "Failed loading language 'xyz'"), ocr.UnknownLanguageError),
        (pytesseract.TesseractError(1, "out of memory"), pytesseract.TesseractError),
    ],
    ids=["missing", "language", "other"],
)
def test_errors_are_the_same_with_and_without_notes(
        monkeypatch: pytest.MonkeyPatch, rows: tuple[str, ...], raised: Exception, expected: type[Exception]
) -> None:
    def fail(*args: object, **options: object) -> None:
        raise raised

    monkeypatch.setattr(pytesseract, "image_to_string", fail)
    monkeypatch.setattr(pytesseract, "image_to_pdf_or_hocr", fail)

    with pytest.raises(expected):
        _read(caption(*rows))


# -------------------------------------------------------------------------------
# With the real Tesseract;
# -------------------------------------------------------------------------------
@needs_tesseract
@pytest.mark.parametrize("fill", [144, 235])
@pytest.mark.parametrize(
    "rows",
    [
        ("♪ She walks along the river ♪",),
        ("♪ She walks along the river", "and never looks back ♪"),
        ("♫ She walks along the river ♫", "♫ and never looks back ♫"),
        ("♪ She walks along the river",),
        ("She walks along the river ♪",),
        ("Listen to this ♪ and then to that",),
        ("- ♪ She walks along ♪", "- Where are you going?"),
        ("ANNA: ♪ She walks along ♪",),
        ("(♪ She walks along ♪)",),
        ("♪ R&B <live> ♪",),
        ("♪", "She walks along the river", "♪"),
        ("♪♪",),
        ("J She walks along the river J",),
    ],
)
def test_tesseract_reads_captions_with_notes(rows: tuple[str, ...], fill: int) -> None:
    assert _read(caption(*rows, fill=fill)) == "\n".join(rows)


@needs_tesseract
def test_every_image_of_a_caption_keeps_its_notes() -> None:
    upper = DecodedImage(image=caption("♪ She walks along ♪"), x=0, y=0, pts_ms=0.0, object_id=0)
    lower = DecodedImage(image=caption("♫"), x=0, y=500, pts_ms=0.0, object_id=1)

    assert ocr.ocr_display_set([lower, upper]) == "♪ She walks along ♪\n♫"
