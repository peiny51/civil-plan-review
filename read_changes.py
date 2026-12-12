"""Locate changes in two drawing revisions and read the affected text."""

from math import ceil
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont, ImageOps

from compare_plans import (
    Box,
    ChangeRegion,
    compare_revisions,
    draw_change_boxes,
    find_detail_crops,
    highlight_changes,
    measure_change_regions,
    pad_box,
)
from match_symbols import find_template_matches
from read_legend import locate_ruled_legend, read_legend_templates
from recognize_symbols import (
    MAX_IMAGE_SIDE,
    SYMBOL_PADDING,
    describe_component_changes,
    qwen_session,
    read_components,
)
from render_plans import PROJECT_DIR, SAMPLES_DIR, render_page
from review_report import write_review_html


OUTPUT_DIR = PROJECT_DIR / "output" / "C-101"
BEFORE_PDF = SAMPLES_DIR / "c101-rev-a.pdf"
AFTER_PDF = SAMPLES_DIR / "c101-rev-b.pdf"
SYMBOL_LEGEND = SAMPLES_DIR / "c101-symbol-legend.png"
UPSCALE_FACTOR = 3
OCR_BORDER = 4
MIN_WORD_CONFIDENCE = 60
MAX_MASK_WORD_HEIGHT_FRACTION = 2 / 3
MIN_CHANGED_INK_FRACTION = 0.60
DETAIL_OCR_SCALE = 2


class RegionReading(NamedTuple):
    """Keep confirmed text and mask coordinates separate from review-only text."""

    text: str
    word_boxes: list[Box]
    review_lines: list[str]


class SparseLine(NamedTuple):
    """An OCR line, its image-local rectangle, and whether its ink supports a change."""

    text: str
    box: Box
    changed: bool


class DetailLabel(NamedTuple):
    """A possible label change in page coordinates and its supporting preview."""

    direction: str
    text: str
    box: Box
    preview: str


def same_location(first: Box, second: Box) -> bool:
    """Treat boxes as the same location when they share over half the smaller box's area."""
    x0, y0, x1, y1 = first
    a0, b0, a1, b1 = second
    width = max(0, min(x1, a1) - max(x0, a0))
    height = max(0, min(y1, b1) - max(y0, b0))
    return width * height > min((x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0)) / 2


def record_location(locations: list[Box], location: Box) -> bool:
    """Record a new location, returning false when another crop already reported it."""
    if any(same_location(location, previous) for previous in locations):
        return False
    locations.append(location)
    return True


def prepare_ocr_image(crop: Image.Image, scale: int, *, mask: bool = False) -> Image.Image:
    """Pad and enlarge an OCR crop, preserving exact mask values when requested."""
    fill, sampling = (0, Image.Resampling.NEAREST) if mask else (255, Image.Resampling.LANCZOS)
    padded = ImageOps.expand(crop, border=OCR_BORDER, fill=fill)
    return padded.resize((padded.width * scale, padded.height * scale), sampling)


def ocr_box_on_page(box: Box, crop_box: Box, scale: int) -> Box:
    """Undo the OCR border and scale, rounding outward to cover the original strokes."""
    left, top, right, bottom = box
    origin_x, origin_y = crop_box[0] - OCR_BORDER, crop_box[1] - OCR_BORDER
    return (
        origin_x + left // scale, origin_y + top // scale,
        origin_x + ceil(right / scale), origin_y + ceil(bottom / scale),
    )


def read_sparse_lines(image: Image.Image, changes: Image.Image | None = None) -> list[SparseLine]:
    """Return legible OCR lines and flag words whose visible strokes mostly changed."""
    data = pytesseract.image_to_data(image, lang="eng", config="--psm 11", output_type=pytesseract.Output.DICT)
    lines: dict[tuple[int, int, int], list[SparseLine]] = {}
    if changes is not None:
        ink = np.asarray(image) < 180
        changed_ink = ink & (np.asarray(changes) != 0)
    for index, word in enumerate(data["text"]):
        if float(data["conf"][index]) < MIN_WORD_CONFIDENCE or not any(character.isalnum() for character in word):
            continue
        line = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
        x, y = data["left"][index], data["top"][index]
        right, bottom = x + data["width"][index], y + data["height"][index]
        supported = False
        if changes is not None:
            word_area = (slice(y, bottom), slice(x, right))
            ink_count = np.count_nonzero(ink[word_area])
            supported = np.count_nonzero(changed_ink[word_area]) > ink_count * MIN_CHANGED_INK_FRACTION
        lines.setdefault(line, []).append(SparseLine(word, (x, y, right, bottom), supported))
    result = []
    for words in lines.values():
        left, top, right, bottom = zip(*(word.box for word in words))
        result.append(SparseLine(
            " ".join(word.text for word in words),
            (min(left), min(top), max(right), max(bottom)),
            any(word.changed for word in words),
        ))
    return result


def read_detail_labels(
    before: Image.Image, after: Image.Image, box: Box, added: Image.Image, removed: Image.Image,
    preview: str,
) -> list[DetailLabel]:
    """Find text changes with pixel evidence, retaining their positions for merging."""
    readings = []
    for page, mask in ((before, removed), (after, added)):
        enlarged = prepare_ocr_image(page.crop(box).convert("L"), DETAIL_OCR_SCALE)
        changes = prepare_ocr_image(mask.crop(box), DETAIL_OCR_SCALE, mask=True)
        readings.append(read_sparse_lines(enlarged, changes))
    previous, revised = readings
    labels = []
    for direction, current, other in (("removed", previous, revised), ("added", revised, previous)):
        for text, location, changed in current:
            name = text.casefold()
            if not changed or any(line.text.casefold() == name and same_location(location, line.box) for line in other):
                continue
            page_box = ocr_box_on_page(location, box, DETAIL_OCR_SCALE)
            labels.append(DetailLabel(direction, text, page_box, preview))
    return labels


def describe_detail_labels(labels: list[DetailLabel]) -> list[str]:
    """Merge repeated or clipped readings at the same location, preferring the fuller text."""
    kept: list[DetailLabel] = []
    # Prefer the complete line if a neighboring crop read only its beginning or end.
    for reading in sorted(labels, key=lambda item: len(item.text), reverse=True):
        text = reading.text.casefold()
        if any(
            reading.direction == previous.direction
            and text in previous.text.casefold()
            and same_location(reading.box, previous.box)
            for previous in kept
        ):
            continue
        kept.append(reading)
    by_preview: dict[tuple[str, str], dict[str, None]] = {}
    for reading in kept:
        by_preview.setdefault((reading.direction, reading.preview), {})[reading.text] = None
    return [
        f"  Possible {direction} labels ({preview}): {' | '.join(texts)}."
        for (direction, preview), texts in by_preview.items()
    ]


def read_region(image: Image.Image, box: Box, *, changes: Image.Image | None = None) -> RegionReading:
    """Read one line, optionally whitening pixels outside a page-sized change mask."""
    # Read a little extra space along the text line to include unchanged units.
    text_box = pad_box(box, image.size, x_padding=22, y_padding=0)
    crop = image.crop(text_box).convert("L")
    if changes is not None:
        crop = Image.composite(crop, Image.new("L", crop.size, 255), changes.crop(text_box))
    enlarged = prepare_ocr_image(crop, UPSCALE_FACTOR)
    data = pytesseract.image_to_data(
        enlarged, lang="eng", config="--psm 7", output_type=pytesseract.Output.DICT
    )
    words = []
    word_boxes = []
    has_uncertain_word = False
    for index, word in enumerate(data["text"]):
        if not word.strip():
            continue
        if float(data["conf"][index]) < MIN_WORD_CONFIDENCE:
            has_uncertain_word = True
            continue
        words.append(word)
        # Punctuation can stay in the transcript, but linework mistaken for punctuation must not trigger masking.
        if (
            not any(character.isalnum() for character in word)
            or data["height"][index] > (box[3] - box[1]) * UPSCALE_FACTOR * MAX_MASK_WORD_HEIGHT_FRACTION
        ):
            continue
        left = data["left"][index]
        top = data["top"][index]
        right = left + data["width"][index]
        bottom = top + data["height"][index]
        word_box = ocr_box_on_page((left, top, right, bottom), text_box, UPSCALE_FACTOR)
        word_boxes.append(pad_box(word_box, image.size, x_padding=1, y_padding=1))

    review_lines = [line.text for line in read_sparse_lines(enlarged)] if not word_boxes else []
    return RegionReading("" if has_uncertain_word else " ".join(words), word_boxes, review_lines)


def describe_review_text(before: RegionReading, after: RegionReading) -> list[str]:
    """Label fallback OCR as possible labels, without asserting a change or an object association."""
    return [
        f"  {revision} text candidates (review only): {' | '.join(reading.review_lines)}"
        for revision, reading in (("Before", before), ("After", after))
        if reading.review_lines
    ]


def describe_change(region: ChangeRegion, old_text: str | None, new_text: str | None) -> str:
    """Describe the region's pixel directions and OCR results for the report."""
    _, has_added, has_removed = region
    if has_added and has_removed:
        marks = "Drawing marks added and removed."
    elif has_added:
        marks = "Drawing marks added."
    else:
        marks = "Drawing marks removed."

    if old_text is None and new_text is None:
        return marks
    if old_text and new_text and old_text != new_text:
        text_change = f"Text changed from {old_text} to {new_text}."
    elif old_text != new_text:
        text_change = f"Review required ({old_text or '[unread]'} -> {new_text or '[unread]'})."
    else:
        text_change = "No confirmed text change."

    return f"{marks} {text_change}"


def save_detail_preview(
    path: Path, box: Box, before: Image.Image, after: Image.Image, overlay: Image.Image,
    *, annotations: tuple[list[tuple[Box, str]], list[tuple[Box, str]]] | None = None,
) -> None:
    """Save aligned before, after and difference panels, with optional local match boxes."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    header = 28
    gap = 8
    font = ImageFont.load_default(size=16)
    panels = (("Before", before), ("After", after), ("Pixel differences", overlay))
    panel_width = max(width, ceil(max(font.getlength(label) for label, _ in panels)) + gap)
    preview = Image.new("RGB", (panel_width * len(panels) + gap * (len(panels) - 1), height + header), "#eef2f6")
    draw = ImageDraw.Draw(preview)
    for index, (label, image) in enumerate(panels):
        x = index * (panel_width + gap)
        draw.text((x + 4, 5), label, fill="#172132", font=font)
        preview.paste(image.crop(box), (x, header))
        if annotations is not None and index < len(annotations):
            for (x0, y0, x1, y1), text in annotations[index]:
                draw.rectangle((x + x0, header + y0, x + x1 - 1, header + y1 - 1), outline="#00745b", width=2)
                draw.text((x + x0, max(header, header + y0 - 16)), text, fill="#00745b", stroke_width=1,
                          stroke_fill="white")
    preview.save(path)


def describe_template_matches(
    path: Path, box: Box, before: Image.Image, after: Image.Image, overlay: Image.Image,
    templates: dict[str, Image.Image],
    *, seen: dict[tuple[int, str], list[Box]] | None = None,
) -> list[str]:
    """Report distinct shape matches by revision and save a preview of their local positions."""
    candidates: tuple[list[tuple[Box, str]], list[tuple[Box, str]]] = ([], [])
    crops = (before.crop(box), after.crop(box))
    lines = []
    for index, (name, template) in enumerate(templates.items(), start=1):
        counts = []
        for revision, (crop, annotations) in enumerate(zip(crops, candidates, strict=True)):
            matches = find_template_matches(crop, template)
            count = 0
            for location, score in matches:
                x0, y0, x1, y1 = location
                left, top = box[:2]
                page_box = (left + x0, top + y0, left + x1, top + y1)
                if seen is None or record_location(seen.setdefault((revision, name), []), page_box):
                    annotations.append((location, f"[{index}] {score:.2f}"))
                    count += 1
            counts.append(count)
        if seen is None and any(counts):
            lines.append(f"  Template candidates (review only), [{index}] {name}: {counts[0]} before, {counts[1]} after.")
    if any(candidates):
        save_detail_preview(path, box, before, after, overlay, annotations=candidates)
        lines.append(f"  Template match preview: {path.name}")
    return lines


def review_plans(
    before_pdf: Path, after_pdf: Path, output_dir: Path, legend: Path | None = None,
    *, region_limit: int | None = None, template_dir: Path | None = None, auto_legend: bool | None = None,
) -> str:
    """Review two PDFs, optionally deriving symbol samples from their legend or a supplied directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    before_path = output_dir / "before.png"
    after_path = output_dir / "after.png"
    render_page(before_pdf, before_path)
    render_page(after_pdf, after_path)
    templates = {}
    if template_dir is not None:
        for path in sorted(template_dir.glob("*.png")):
            with Image.open(path) as template:
                templates[path.stem] = template.convert("L")

    with Image.open(before_path) as before, Image.open(after_path) as after, qwen_session(legend) as server_url:
        lines = []
        if auto_legend is True or (auto_legend is None and legend is None and not templates):
            for revision, page in (("after", after), ("before", before)):
                legend_image = locate_ruled_legend(page)
                automatic = read_legend_templates(legend_image) if legend_image is not None else {}
                if automatic:
                    legend_image.save(output_dir / "detected-legend.png")
                    templates = {**automatic, **templates}
                    lines.append(f"Legend templates read automatically from the {revision} drawing: {len(automatic)}.")
                    break
            else:
                lines.append("Review required: no readable symbol and description pairs were found in a ruled legend.")
        aligned_after, added, removed, (dx, dy) = compare_revisions(before, after)
        if dx or dy:
            lines.append(f"Alignment corrected a revision offset of ({dx:+d}, {dy:+d}) pixels.")
        measured = measure_change_regions(added, removed)
        if region_limit is not None and region_limit < len(measured):
            lines.append(f"Limited review: showing {region_limit} of {len(measured)} change regions.")
            measured = sorted(measured, key=lambda region: region[1] + region[2], reverse=True)[:region_limit]
        boxes = [box for box, _, _ in measured]
        labels = [f"#{number}" for number in range(1, len(boxes) + 1)]
        confirmed_symbols = set()
        comparison = highlight_changes(aligned_after, added, removed)
        draw_change_boxes(comparison, boxes, labels=labels).save(output_dir / "comparison-boxes.png")

        for label, (box, addition_count, removal_count) in zip(labels, measured, strict=True):
            left, top, right, bottom = pad_box(box, before.size, x_padding=SYMBOL_PADDING, y_padding=0)
            has_added, has_removed = addition_count > 0, removal_count > 0
            region = (box, has_added, has_removed)
            if max(right - left, bottom - top) > MAX_IMAGE_SIDE:
                details = find_detail_crops(added, removed, box, MAX_IMAGE_SIDE // 2)
                lines.append(f"{label}  {describe_change(region, None, None)} Checked {len(details)} difference crops.")
                detail_labels = []
                seen_symbols: dict[tuple[int, str], list[Box]] = {}
                component_names: tuple[set[str], set[str]] = (set(), set())
                for index, detail in enumerate(details, start=1):
                    detail_id = f"{label[1:]}-{index}"
                    preview = f"detail-{detail_id}.png"
                    save_detail_preview(output_dir / preview, detail, before, aligned_after, comparison)
                    lines.append(f"  Detail {detail} ({preview})")
                    detail_labels.extend(read_detail_labels(before, aligned_after, detail, added, removed, preview))
                    if templates:
                        lines.extend(describe_template_matches(
                            output_dir / f"template-{detail_id}.png", detail, before, aligned_after,
                            comparison, templates, seen=seen_symbols,
                        ))
                    readings = read_components(
                        before, aligned_after, detail, legend, server_url=server_url, from_large_region=True,
                    )
                    for names, found in zip(component_names, readings, strict=True):
                        names.update(found or ())
                lines.extend(describe_detail_labels(detail_labels))
                for index, name in enumerate(templates, start=1):
                    old_count = len(seen_symbols.get((0, name), ()))
                    new_count = len(seen_symbols.get((1, name), ()))
                    if old_count or new_count:
                        lines.append(
                            f"  Template candidates (review only), [{index}] {name}: "
                            f"{old_count} distinct before, {new_count} distinct after."
                        )
                for revision, names in zip(("Before", "After"), component_names, strict=True):
                    if names:
                        lines.append(f"  {revision} model candidates (review only): {', '.join(sorted(names))}.")
                lines.append("  Component changes require review against the detail images.")
                continue

            old = read_region(before, box)
            new = read_region(aligned_after, box)
            description = describe_change(region, old.text, new.text)
            readings = read_components(
                before, aligned_after, box, legend, (old.word_boxes, new.word_boxes), server_url=server_url,
            )
            symbol_change = describe_component_changes(readings)
            lines.append(f"{label}  {description} {symbol_change}")
            if None not in readings and symbol_change != "No component change detected.":
                confirmed_symbols.add(int(label[1:]))
            if old.text != new.text and any(readings):
                lines.append("  Text-to-component association requires review.")
            if templates:
                lines.extend(describe_template_matches(
                    output_dir / f"template-{label[1:]}.png", box, before, aligned_after, comparison, templates,
                ))
            lines.extend(describe_review_text(old, new))
            # A directional mask can clip glyphs, so retry text is only report evidence.
            if has_added != has_removed:
                direction, page, mask, reading = (
                    ("added", aligned_after, added, new) if has_added else ("removed", before, removed, old)
                )
                if not any(character.isalnum() for character in reading.text):
                    candidate = read_region(page, box, changes=mask)
                    if candidate.text and candidate.word_boxes:
                        lines.append(f"  Possible {direction} text (review only): {candidate.text}")

    if not measured:
        lines.append("No changes found.")
    report = "\n".join(lines) + "\n"
    (output_dir / "changes.txt").write_text(report, encoding="utf-8")
    write_review_html(output_dir / "review.html", report, boxes, (dx, dy), confirmed_symbols)
    return report


def main() -> None:
    """Generate a complete comparison using the drawing paths set at the top of the file."""
    print(review_plans(BEFORE_PDF, AFTER_PDF, OUTPUT_DIR, SYMBOL_LEGEND), end="")


if __name__ == "__main__":
    main()
