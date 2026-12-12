"""Read compact graphic samples and their descriptions from ruled drawing legends."""

from typing import NamedTuple

import numpy as np
import pytesseract
from PIL import Image
from scipy import ndimage

from compare_plans import Box


class LegendWord(NamedTuple):
    """An OCR word and its position in the image passed to Tesseract."""

    text: str
    box: Box


def ocr_words(image: Image.Image) -> list[LegendWord]:
    """Return legible OCR words and their coordinates for locating table headings and descriptions."""
    data = pytesseract.image_to_data(image, lang="eng", config="--psm 11", output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        if float(data["conf"][i]) < 60 or not text.strip():
            continue
        x, y = data["left"][i], data["top"][i]
        words.append(LegendWord(text, (x, y, x + data["width"][i], y + data["height"][i])))
    return words


def line_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the start and exclusive end of each continuous line in a one-dimensional mask."""
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(start), int(end)) for start, end in zip(ends[::2], ends[1::2], strict=True)]


def straight_lines(ink: np.ndarray, axis: int, length: int) -> np.ndarray:
    """Keep dark runs long enough to be table rulings, using directional erosion and dilation."""
    length = max(3, length) | 1
    short_marks_removed = ndimage.minimum_filter1d(ink, length, axis=axis, mode="constant")
    return ndimage.maximum_filter1d(short_marks_removed, length, axis=axis, mode="constant")


def locate_ruled_legend(page: Image.Image) -> Image.Image | None:
    """Crop a ruled table around a LEGEND heading detected on the rendered page."""
    gray = page.convert("L")
    overview = gray.copy()
    overview.thumbnail((3400, 3400))
    for word, (x0, y0, x1, y1) in ocr_words(overview):
        if word.strip(" :.").casefold() != "legend":
            continue
        x = (x0 + x1) * gray.width // (2 * overview.width)
        heading_top = y0 * gray.height // overview.height
        heading_bottom = y1 * gray.height // overview.height
        horizontal = straight_lines(np.asarray(gray) < 160, axis=1, length=gray.width // 24)
        crossings = line_runs(horizontal[:, x])
        above = [end for _, end in crossings if end <= heading_top]
        below = [start for start, _ in crossings if start >= heading_bottom]
        if not above or len(below) < 2:
            continue
        separator = below[0]
        row_spacing = below[1] - separator
        bottom = separator
        for line in below[1:]:
            if line - bottom > 2 * row_spacing:
                break
            bottom = line
        for left, right in line_runs(horizontal[separator, :]):
            if left <= x < right:
                return gray.crop((left, above[-1] - 1, right, bottom + 1))
    return None


def words_in_box(words: list[LegendWord], box: Box) -> list[LegendWord]:
    """Select OCR words whose centers fall within one table cell."""
    left, top, right, bottom = box
    return [word for word in words if left <= (word.box[0] + word.box[2]) / 2 < right
            and top <= (word.box[1] + word.box[3]) / 2 < bottom]


def read_legend_templates(legend: Image.Image) -> dict[str, Image.Image]:
    """Pair compact, non-text symbols with OCR descriptions in adjacent cells of a ruled legend."""
    pixels = np.asarray(legend.convert("L"))
    height, width = pixels.shape
    ink = pixels < 160
    horizontal = straight_lines(ink, axis=1, length=width // 24)
    vertical = straight_lines(ink, axis=0, length=height // 8)
    columns = [0, *((start + end) // 2 for start, end in line_runs(vertical.sum(axis=0) > height / 5)), width]
    grid = ndimage.binary_dilation(horizontal | vertical)
    cleaned = np.where(grid, 255, pixels)
    words = ocr_words(Image.fromarray(cleaned))
    templates = {}
    for left, divider, right in zip(columns, columns[1:], columns[2:]):
        symbols = words_in_box(words, (left, 0, divider, height))
        descriptions = words_in_box(words, (divider, 0, right, height))
        symbol_headers = [word for word in symbols if word.text.strip(" :.").casefold() in {"sym", "symbol"}]
        description_headers = [word for word in descriptions if word.text.strip(" :.").casefold() == "description"]
        if not symbol_headers or not description_headers:
            continue
        symbol_header, description_header = symbol_headers[0].box, description_headers[0].box
        if min(symbol_header[3], description_header[3]) <= max(symbol_header[1], description_header[1]):
            continue
        row_lines = line_runs(horizontal[:, left:right].sum(axis=1) > (right - left) * 0.7)
        rows = [(start + end) // 2 for start, end in row_lines]
        for top, bottom in zip(rows, rows[1:]):
            if top < max(symbol_header[3], description_header[3]):
                continue
            if words_in_box(symbols, (left, top, divider, bottom)):
                continue
            caption = words_in_box(descriptions, (divider, top, right, bottom))
            cell = cleaned[top:bottom, left:divider]
            y, x = np.where(cell < 215)
            if not caption or not x.size:
                continue
            crop = cell[y.min():y.max() + 1, x.min():x.max() + 1]
            if min(crop.shape) < 5 or max(crop.shape) > 2.5 * min(crop.shape):
                continue
            name = " ".join(word.text for word in caption)
            templates.setdefault(name, Image.fromarray(crop))
    return templates
