"""
ocr.py OCR for PGS Subtitle Images
Author: Frank Hoffmann
AI Assistent: Anthropic Claude AI - Sonnet 4.6
Date: 22.03.2026
License: MIT
Description: Takes DecodedImage objects from 'sup_decoder.py' and returns recognized text.
============================================================

Pipline per image:
    1. Preprocess: RGBA -> grayscale, upscale, contrast, threshold
    2. Tesseract OCR -> raw text
    3. Postprocess: clean up whitespace and common OCR mistakes

Music notes (♪ ♫) are found in the image by 'music_notes.py', because Tesseract can't read
them. Tesseract gets such an image without its notes, and the notes are put back into the
text where they stand in the image. Images without a note are read as before.

Tesseract Config:
    - PSM 6: Assume a uniform block of text (best for subtitles)
    - OEM 3: Default engine (LSTM + legacy)

Dependencies:
    - pip install pytesseract pillow numpy
    - apt install tesseract-ocr tesseract-ocr-<lang>
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytesseract
from PIL import Image, ImageFilter, ImageOps

from sup2srt.music_notes import MusicNote, find_music_notes
from sup2srt.sup_decoder import DecodedImage


# -------------------------------------------------------------------------------
# Configuration;
# -------------------------------------------------------------------------------

# Tesseract page segmentation modes relevant for subtitles:
#   PSM_BLOCK   = 6
#   PSM_LINE    = 7
PSM_BLOCK   = 6
PSM_LINE    = 7

# Scale factor applied before OCR.
# Tesseract works best with characters heights of ~30-50px.
# Subtitle bitmaps are often only 20-30px tall -> upscaling helps therefore a lot.
UPSCALE_FACTOR = 2.0

# Binarization threshold (0-255).
# Pixels brighter than this become white (text), darker becomes black (bg).
# Subtitles are almost always light text on dark/transparent background.
BINARY_THRESHOLD = 80

# Adaptive threshold for dim text.
# UHD discs draw subtitles in grey (luma ~144-150 instead of ~235), which the fixed
# threshold above turns entirely white, so Tesseract reads nothing. The cut-off
# therefore follows each image's own text brightness: a pixel counts as text when its
# luma exceeds TEXT_LUMA_FRACTION of the image's peak luma (the TEXT_PEAK_PERCENTILE
# of its pixels with alpha >= VISIBLE_ALPHA). The fraction is the fixed threshold's
# ratio for standard white text (luma 175 of 235), so such images are binarized
# exactly as before. The threshold (after inversion) is never set below
# BINARY_THRESHOLD, i.e. the luma cut-off never rises above 175: bright text keeps
# the fixed threshold. Images whose peak is below MIN_TEXT_LUMA hold no readable
# text (shadows, boxes) and keep the fixed threshold too.
TEXT_LUMA_FRACTION = 0.745
TEXT_PEAK_PERCENTILE = 99
VISIBLE_ALPHA = 128
MIN_TEXT_LUMA = 64

# Music notes are looked for at these shares of the text's brightness, and in the binarized
# image. The anti-aliased stem of a small note only shows at a low share, while a grey
# outline glues the letters together there.
NOTE_LUMA_FRACTIONS = (0.3, 0.5)

# The width of a space, as a share of the height of a music note. Fonts differ, so this can't
# always tell ♪♪ from ♪ ♪, but nothing else depends on it being exact.
SPACE_WIDTH = 0.35

# These signs stand directly before or after the music note that they enclose.
OPENING = "([{\"'“‘«"
CLOSING = ")]}\"'”’»"



# -------------------------------------------------------------------------------
# Data Classes;
# -------------------------------------------------------------------------------
@dataclass
class OCRResult:
    """
    OCR result for a single DecodedImage.
    """
    text: str           # Cleaned recognized text;
    raw_text: str       # Raw Tesseract output (for debugging);
    pts_ms: float       # Start timestamp in ms (from DecodedImage);
    object_id: int



# -------------------------------------------------------------------------------
# Image Presprocessing;
# -------------------------------------------------------------------------------
def text_luma(gray: Image.Image, alpha: Image.Image) -> float | None:
    """
    Brightness of the text in one flattened greyscale image, None if it holds no readable text.
    """
    luma = np.asarray(gray)
    visible = luma[np.asarray(alpha) >= VISIBLE_ALPHA]
    if visible.size == 0: return None

    peak = float(np.percentile(visible, TEXT_PEAK_PERCENTILE))
    return peak if peak >= MIN_TEXT_LUMA else None


def binary_threshold(gray: Image.Image, alpha: Image.Image) -> int:
    """
    Binarization threshold (applied after inversion) for one flattened greyscale image.

    BINARY_THRESHOLD for standard white text; higher for dim text, so that grey text
    still counts as text. See TEXT_LUMA_FRACTION.
    """
    peak = text_luma(gray, alpha)
    if peak is None: return BINARY_THRESHOLD

    return max(BINARY_THRESHOLD, 255 - round(peak * TEXT_LUMA_FRACTION))


def _flatten(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    Greyscale of a subtitle RGBA image on a black background, and its alpha channel.
    """
    alpha = image.split()[3]
    bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
    bg.paste(image, mask=alpha)                 # Alpha channel as mask;
    return bg.convert("L"), alpha               # L = greyscale;


def _rgba_to_binary(image: Image.Image) -> Image.Image:
    """
    Convert an RGBA subtitle image to a high-contrast black-on-white binary image suitable for Tesseract.

    Steps:
        1. Composite onto black background (flatten alpha correctly)
        2. Convert to greyscale
        3. Invert (subtitle text is bright -> make it dark for Tesseract)
        4. Apply threshold -> pure black/white (adaptive for dim text)
    """
    # 1. Flatten alpha onto black background;
    gray, alpha = _flatten(image)
    threshold = binary_threshold(gray, alpha)

    # 2. Invert: bright subtitle text becomes dark;
    gray = ImageOps.invert(gray)

    # 3. Binarize;
    binary = gray.point(lambda px: 0 if px < threshold else 255, "L")

    return binary


def preprocess(image: Image.Image, upscale: float = UPSCALE_FACTOR) -> Image.Image:
    """
    Full preprocessing pipeline for a subtitle RGBA image.

    Returns a binary (black text on white background) PIL image, upscaled and sharpened, ready for Tesseract.
    """
    return _enlarge(_rgba_to_binary(image), upscale)


def _enlarge(binary: Image.Image, upscale: float) -> Image.Image:
    """
    Upscale and sharpen a binary image.
    """
    # Upscale using LANCZOS for best quality with text;
    if upscale != 1.0:
        new_w = int(binary.width * upscale)
        new_h = int(binary.height * upscale)
        binary = binary.resize((new_w, new_h), Image.Resampling.LANCZOS)

    binary = binary.filter(ImageFilter.SHARPEN)

    return binary



# -------------------------------------------------------------------------------
# OCR;
# -------------------------------------------------------------------------------
def _build_tesseract_config(lang: str, psm: int) -> str:
    """
    Build the Tesseract config string.
    """
    return f"--oem 3 --psm {psm} -l {lang}"


class TesseractNotFoundError(RuntimeError):
    """
    Raised when the Tesseract binary cannot be found on the system.
    """


class UnknownLanguageError(ValueError):
    """
    Raised when a Tesseract language pack is not installed.
    """
    def __init__(self, lang: str):
        self.lang = lang
        super().__init__(
            f"Tesseract language pack '{lang}' is not installed.\n"
            f"To list all installed languages run: tesseract --list-langs"
        )


def validate_language(lang: str) -> None:
    """
    Check that all requested language packs are installed before starting OCR.

    Tesseract supports combined languages like 'eng+deu'. Each part is validated
    individually. Raises 'UnkownLanguageError' with a helpful message on the first
    missing pack, 'TesseractNotFoundError' if Tesseract itself is not found.
    """
    try: installed = pytesseract.get_languages(config="")
    except pytesseract.TesseractNotFoundError:
        raise TesseractNotFoundError(
            "Tesseract is not installed or not on PATH.\n"
            "Checkout the official Tesseract project to find instructions to install it."
        )

    for part in lang.split("+"):
        if part and part not in installed:
            raise UnknownLanguageError(part)


def run_ocr(image: Image.Image, lang: str = "eng", psm: int = PSM_BLOCK) -> str:
    """
    Run Tesseract OCR on a preprocessed image.

    :param image: Preprocessed binary PIL image (black text on white bg)
    :param lang:  Tesseract language code (e.g. 'deu', 'eng', 'fra')
    :param psm:   Page segmentation mode (6 = block, 7 = single line)
    :return:      Raw Tesseract output string
    """
    return _run_tesseract(pytesseract.image_to_string, image, lang, psm)


def _run_tesseract(
        read: Callable[..., Any], image: Image.Image, lang: str, psm: int, extra: str = "", **options: Any
) -> Any:
    """
    Call one of pytesseract's functions and translate its errors.
    """
    config = f"{_build_tesseract_config(lang, psm)} {extra}".strip()
    try:
        return read(image, config=config, **options)

    except pytesseract.TesseractNotFoundError:
        raise TesseractNotFoundError("Tesseract is not installed or not in PATH.")

    except pytesseract.TesseractError as e:
        msg = str(e)
        if "Failed loading language" in msg or "Could not initialize tesseract" in msg:
            raise UnknownLanguageError(lang)
        raise



# -------------------------------------------------------------------------------
# Images with Music Notes;
# -------------------------------------------------------------------------------
@dataclass
class _Row:
    """
    One row of an image: its characters (left side, right side, sign; words start with a space)
    and its notes with their places.
    """
    top: float
    bottom: float
    characters: list[tuple[float, float, str]] = field(default_factory=list)
    notes: list[tuple[float, MusicNote]] = field(default_factory=list)

    def shared_with(self, note: MusicNote) -> float:
        """
        How much of a note's height this row covers. A row of dots or dashes counts as a full one.
        """
        height = note.bottom - note.top
        missing = max(0.0, height - (self.bottom - self.top)) / 2
        return (min(note.bottom, self.bottom + missing) - max(note.top, self.top - missing)) / height

    def _characters_before(self, place: float) -> int:
        """
        How many characters stand before a place. Tesseract knows exactly where a row starts and
        ends, but only roughly where a character inside it starts, so there the nearest one counts.
        """
        count = len(self.characters)
        if not count or place <= self.characters[0][0]: return 0
        if place >= self.characters[-1][1]: return count
        return min(range(1, count), key=lambda number: abs(self.characters[number][0] - place), default=count)

    def write(self) -> str:
        """
        The text with its notes, from left to right. There is a space next to a note, except
        inside brackets or quotes and between notes that stand close together.
        """
        notes = sorted(self.notes, key=lambda placed: placed[1].left)
        cuts = [0, *(self._characters_before(place) for place, _ in notes), len(self.characters)]
        between = [
            "".join(sign for _, _, sign in self.characters[low:high]).strip() for low, high in zip(cuts, cuts[1:])
        ]
        text = between[0]
        for number, (_, note) in enumerate(notes):
            if number and not between[number]:
                apart = note.left - notes[number - 1][1].right >= SPACE_WIDTH * (note.bottom - note.top)
            else:
                apart = bool(text.split(" ")[-1].strip(OPENING))
            text += " " * apart + note.sign

            after = between[number + 1]
            text += " " * bool(after.split(" ")[0].strip(CLOSING)) + after

        return text


def _find_notes(image: Image.Image) -> list[MusicNote]:
    """
    The music notes in a subtitle RGBA image.
    """
    gray, alpha = _flatten(image)
    luma = text_luma(gray, alpha)
    if luma is None: return []

    binarized = 255 - binary_threshold(gray, alpha)
    levels = [*(share * luma for share in NOTE_LUMA_FRACTIONS), binarized]
    return find_music_notes(np.asarray(gray), levels)


def _run_ocr_around_notes(
        image: Image.Image, notes: list[MusicNote], lang: str, psm: int, upscale: float
) -> str:
    """
    Run Tesseract OCR on a subtitle RGBA image without its music notes, and put them back into the text.
    """
    ink = np.asarray(_rgba_to_binary(image)) == 0
    for note in notes:
        ink[note.top : note.bottom, note.left : note.right] &= ~note.mask

    ink, places = _close_gaps(ink, notes)
    rows = _read_rows(ink, lang, psm, upscale) if ink.any() else []
    for note, place in zip(notes, places):
        row = min(rows, key=lambda row: abs(row.top + row.bottom - note.top - note.bottom), default=None)
        if row is None or row.shared_with(note) < 1 / 3:
            row = _Row(note.top, note.bottom)
            rows.append(row)
        row.notes.append((place, note))

    rows.sort(key=lambda row: row.top + row.bottom)
    return "\n".join(row.write() for row in rows)


def _close_gaps(ink: np.ndarray, notes: list[MusicNote]) -> tuple[np.ndarray, list[float]]:
    """
    Move the text on both sides of a removed note together, as if there had never been one. Next to
    a wide gap Tesseract runs words into each other, and in the gap it reads signs that aren't there.

    :return: The image after that, and the place of each note in it
    """
    surplus = np.zeros_like(ink)
    empty = np.flatnonzero(~ink.any(1))
    gaps = []
    for note in notes:
        # The note's row goes on up to the next empty lines. If that includes some text above or
        # below the note, then it is another row, set very close, and has no gap here to close;
        top = int(empty[empty < note.top].max(initial=-1)) + 1
        bottom = int(empty[empty >= note.bottom].min(initial=len(ink)))
        text = ink[top:bottom].any(0)
        before, after = np.flatnonzero(text[: note.left]), np.flatnonzero(text[note.right :])
        end = start = (note.left + note.right) // 2
        if len(before) and len(after) and not text[note.left : note.right].any():
            # As near to each other as the note was to one of them, but never touching;
            end, start = int(before[-1]) + 1, note.right + int(after[0])
            least = round(SPACE_WIDTH / 2 * (note.bottom - note.top))
            space = max(min(note.left - end, start - note.right), least)
            surplus[top:bottom, end + space : start] = True
        gaps.append(((note.top + note.bottom) // 2, end, start))

    kept = ~surplus
    places = [float(kept[line, :end].sum() + kept[line, end:start].sum() / 2) for line, end, start in gaps]
    order = surplus.argsort(1, kind="stable")   # The surplus is empty, so it can go to the end;
    return np.take_along_axis(ink, order, 1), places


def _read_rows(ink: np.ndarray, lang: str, psm: int, upscale: float) -> list[_Row]:
    """
    The rows of text in a binary image, with the place of every character.
    """
    image = _enlarge(Image.fromarray(np.where(ink, 0, 255).astype(np.uint8)), upscale)
    page = _run_tesseract(
        pytesseract.image_to_pdf_or_hocr, image, lang, psm, "-c hocr_char_boxes=1", extension="hocr"
    )

    def box(element: ElementTree.Element) -> list[float]:
        return [int(number) / upscale for number in re.findall(r"\d+", element.get("title", ""))[:4]]

    rows: list[_Row] = []
    for line in ElementTree.fromstring(page).iter():
        words = [word for word in line if word.get("class") == "ocrx_word"]
        if not words: continue

        _, top, _, bottom = box(line)
        rows.append(_Row(top, bottom))
        for word in words:
            space = " "
            for character in word.iter():
                if character.get("class") != "ocrx_cinfo": continue
                left, _, right, _ = box(character)
                rows[-1].characters.append((left, right, space + (character.text or "")))
                space = ""

    return rows



# -------------------------------------------------------------------------------
# Postprocessing;
# -------------------------------------------------------------------------------

# Common Tesseract substitution errors for subtitle text;
_OCR_SUBSTITUTIONS: list[tuple[re.Pattern, str]] = [
    # Stray pipe/vertical bar that should be 'I' or 'l';
    (re.compile(r"(?<=[a-z])\|(?=[a-z])"), "l"),
    (re.compile(r"\|"),                    "I"),

    # Stray backtick or grave accent;
    (re.compile(r"`"),                     "'"),

    # Double space to single;
    (re.compile(r" {2,}"),                 " "),

    # Trailing/leading whitespace per line;
    (re.compile(r"[ \t]+$", re.MULTILINE), ""),
    (re.compile(r"^[ \t]+", re.MULTILINE), ""),
]


def _normalize_unicode(text: str) -> str:
    """
    Normalize unicode to NFC (composed form) and strip control characters.
    """
    text = unicodedata.normalize("NFC", text)

    # Remove control characters expect newline and tab;
    text = "".join(c for c in text if unicodedata.category(c) != "Cc" or c in "\n\t")

    return text


def postprocess(raw: str) -> str:
    """
    Clean up raw Tesseract output.

    - Normalize unicode
    - Apply common substitute fixes
    - Collapse multiple blank lines into one
    - Strip leading/trailing whitespace
    """
    text = _normalize_unicode(raw)

    for pattern, replacement in _OCR_SUBSTITUTIONS:
        text = pattern.sub(replacement, text)

    # Collapse 3+ consecutive newlines to max 2;
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()



# -------------------------------------------------------------------------------
# Main Entry Point;
# -------------------------------------------------------------------------------
def ocr_image(
        decoded: DecodedImage,
        lang: str = "eng",
        psm: int = PSM_BLOCK,
        upscale: float = UPSCALE_FACTOR
) -> OCRResult:
    """
    Full OCR pipeline for a single DecodedImage.

    :param decoded:     DecodedImage from 'sup_decoder.decode_display_set()'
    :param lang:        Tesseract language string (e.g. 'deu', 'eng', 'deu+eng')
    :param psm:         Tesseract PSM mode
    :param upscale:     Upscale factor applied before OCR
    :return:            OCRResult with cleaned text and metadata
    """
    notes = _find_notes(decoded.image)
    if notes:
        raw = _run_ocr_around_notes(decoded.image, notes, lang, psm, upscale)
    else:
        raw = run_ocr(preprocess(decoded.image, upscale=upscale), lang=lang, psm=psm)
    text = postprocess(raw)

    return OCRResult(
        text=text,
        raw_text=raw,
        pts_ms=decoded.pts_ms,
        object_id=decoded.object_id
    )


def ocr_display_set(
        decoded_images: list[DecodedImage],
        lang: str = "eng",
        psm: int = PSM_BLOCK,
        upscale: float = UPSCALE_FACTOR
) -> str:
    """
    OCR all DecodeImages of one DisplaySet and merge the results.

    Multiple images per DisplaySet (e.g. two seperate subtitle windows)
    are sorted by vertical position (y) and joined with a newline.

    :return: Combined cleaned text for the entire DisplaySet.
    """
    if not decoded_images: return ""

    # Sort by vertical position so top image comes first;
    sorted_images = sorted(decoded_images, key=lambda d: d.y)

    parts = []
    for decoded in sorted_images:
        result = ocr_image(decoded, lang=lang, psm=psm, upscale=upscale)
        if result.text:
            parts.append(result.text)

    return "\n".join(parts)



# -------------------------------------------------------------------------------
# Self Test / Debugging Output;
# -------------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from sup_parser import SupParser, ticks_to_timestamp
    from sup_decoder import decode_display_set

    if len(sys.argv) < 2:
        print("Usage: python ocr.py <subtitle_file.sup> [lang]")
        print("     lang: Tesseract language code, default 'eng'")
        print("     e.g.: python ocr.py movie.sup eng")
        sys.exit(1)

    sup_path = sys.argv[1]
    lang = sys.argv[2] if len(sys.argv) > 2 else "eng"

    print(f"Parsing:        {sup_path}")
    print(f"Language:       {lang}\n")

    parser = SupParser(sup_path)
    display_sets = parser.parse()
    print(f"Display sets: {len(display_sets)}\n")
    print("-" * 40)

    for i, ds in enumerate(display_sets[:20]):
        decoded = decode_display_set(ds)
        if not decoded: continue        # Skip blank events;

        ts = ticks_to_timestamp(ds.pcs.pts)
        text = ocr_display_set(decoded, lang=lang)

        if text:
            print(f"[{i:04d}] {ts}")
            print(text)
            print("-" * 60)

    if len(display_sets) > 20:
        print(f"\n... and {len(display_sets) - 20} more display sets.")