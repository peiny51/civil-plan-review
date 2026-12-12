"""Align two drawing images and highlight their additions and removals."""

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage


DIFFERENCE_THRESHOLD = 64
MAX_ALIGNMENT_SHIFT = 8
ALIGNMENT_SAMPLE_STEP = 4
ALIGNMENT_INK_THRESHOLD = 180
MIN_ALIGNMENT_IMPROVEMENT = 0.20
ADDED_COLOR = "#1D4ED8"
REMOVED_COLOR = "#C62828"
BOX_COLOR = "#A16207"
GROUPING_WINDOW = 9
MIN_REGION_PIXELS = 4
BOX_PADDING = 8
LABEL_REFERENCE_WIDTH = 1584
Box = tuple[int, int, int, int]
ChangeRegion = tuple[Box, bool, bool]
MeasuredRegion = tuple[Box, int, int]


def change_masks(before: Image.Image, after: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Return binary masks for added and removed marks, in that order.

    Match nearby ink within one pixel and require a minimum grayscale
    difference to suppress rendering noise. Raise ValueError for unequal sizes.
    """
    if before.size != after.size:
        raise ValueError(f"images must have the same size (got {before.size} and {after.size})")

    before_gray = before.convert("L")
    after_gray = after.convert("L")

    # The darkest pixel in the other image's 3 by 3 window can explain this stroke.
    neighborhood = ImageFilter.MinFilter(3)
    added = ImageChops.subtract(before_gray.filter(neighborhood), after_gray)
    removed = ImageChops.subtract(after_gray.filter(neighborhood), before_gray)
    mask_values = [255 if level > DIFFERENCE_THRESHOLD else 0 for level in range(256)]
    return added.point(mask_values), removed.point(mask_values)


def estimate_translation(before: Image.Image, after: Image.Image) -> tuple[int, int]:
    """Find the newer page's displacement in pixels when multiple areas support the same shift."""
    radius = MAX_ALIGNMENT_SHIFT
    width, height = before.size
    if min(width, height) <= 2 * radius + 2 * ALIGNMENT_SAMPLE_STEP:
        return 0, 0
    old_ink = np.asarray(before.convert("L")) < ALIGNMENT_INK_THRESHOLD
    new_ink = np.asarray(after.convert("L")) < ALIGNMENT_INK_THRESHOLD
    step = ALIGNMENT_SAMPLE_STEP
    reference = old_ink[radius:height - radius:step, radius:width - radius:step]

    def mismatches(dx: int, dy: int) -> np.ndarray:
        """Compare the same sampled positions against a shifted window of the revision."""
        candidate = new_ink[radius + dy:height - radius + dy:step, radius + dx:width - radius + dx:step]
        return reference != candidate

    baseline = mismatches(0, 0)
    baseline_count = np.count_nonzero(baseline)
    if not baseline_count:
        return 0, 0
    best_count = baseline_count
    best_shift = (0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            count = np.count_nonzero(mismatches(dx, dy))
            if (count, abs(dx) + abs(dy)) < (best_count, sum(map(abs, best_shift))):
                best_count, best_shift = count, (dx, dy)
    if best_count >= baseline_count * (1 - MIN_ALIGNMENT_IMPROVEMENT):
        return 0, 0

    # Require improvement on opposite sides so one local edit cannot align the page.
    corrected = mismatches(*best_shift)
    band_height, band_width = (length // 3 for length in reference.shape)
    opposite_bands = (
        ((baseline[:, :band_width], corrected[:, :band_width]),
         (baseline[:, -band_width:], corrected[:, -band_width:])),
        ((baseline[:band_height, :], corrected[:band_height, :]),
         (baseline[-band_height:, :], corrected[-band_height:, :])),
    )
    for bands in opposite_bands:
        if all(np.count_nonzero(new) < np.count_nonzero(old) * (1 - MIN_ALIGNMENT_IMPROVEMENT)
               for old, new in bands):
            return best_shift
    return 0, 0


def compare_revisions(
    before: Image.Image, after: Image.Image,
) -> tuple[Image.Image, Image.Image, Image.Image, tuple[int, int]]:
    """Return the aligned revision, change masks, and detected displacement in the original revision."""
    if before.size != after.size:
        raise ValueError(f"images must have the same size (got {before.size} and {after.size})")
    dx, dy = estimate_translation(before, after)
    if (dx, dy) == (0, 0):
        added, removed = change_masks(before, after)
        return after, added, removed, (0, 0)

    aligned_after = Image.new("L", after.size, 255)
    aligned_after.paste(after.convert("L"), (-dx, -dy))
    added, removed = change_masks(before, aligned_after)
    width, height = after.size
    overlap = (max(0, -dx), max(0, -dy), min(width, width - dx), min(height, height - dy))
    # The translated canvas has blank strips with no corresponding pixels in the revision.
    valid_pixels = Image.new("L", after.size)
    valid_pixels.paste(255, overlap)
    return aligned_after, ImageChops.multiply(added, valid_pixels), ImageChops.multiply(removed, valid_pixels), (dx, dy)


def highlight_changes(after: Image.Image, added: Image.Image, removed: Image.Image) -> Image.Image:
    """Return the grayscale later drawing with the shared masks colored blue and red."""
    comparison = after.convert("L").convert("RGB")
    comparison.paste(ADDED_COLOR, mask=added)
    comparison.paste(REMOVED_COLOR, mask=removed)
    return comparison


def pad_box(box: Box, size: tuple[int, int], x_padding: int, y_padding: int) -> Box:
    """Expand a box without extending beyond the drawing edges."""
    left, top, right, bottom = box
    width, height = size
    return (
        max(0, left - x_padding),
        max(0, top - y_padding),
        min(width, right + x_padding),
        min(height, bottom + y_padding),
    )


def measure_change_regions(added: Image.Image, removed: Image.Image) -> list[MeasuredRegion]:
    """Return padded boxes and pixel counts for groups that meet the minimum change size."""
    added_pixels = np.asarray(added) != 0
    removed_pixels = np.asarray(removed) != 0
    # Close small gaps in both directions so nearby changed marks share a box.
    grouped = ndimage.maximum_filter(added_pixels | removed_pixels, size=GROUPING_WINDOW)
    labels, _ = ndimage.label(grouped, structure=np.ones((3, 3)))

    regions = []
    for label, (rows, columns) in enumerate(ndimage.find_objects(labels), start=1):
        box = (columns.start, rows.start, columns.stop, rows.stop)
        # Count only changes belonging to this group, even if boxes overlap.
        in_group = labels[rows, columns] == label
        added_count = np.count_nonzero(added_pixels[rows, columns] & in_group)
        removed_count = np.count_nonzero(removed_pixels[rows, columns] & in_group)
        if added_count + removed_count < MIN_REGION_PIXELS:
            continue
        padded_box = pad_box(box, added.size, BOX_PADDING, BOX_PADDING)
        regions.append((padded_box, added_count, removed_count))
    return regions


def detail_starts(length: int, side: int) -> list[int]:
    """Cover one axis with half-overlapping windows, including the far edge."""
    last = max(0, length - side)
    starts = list(range(0, last + 1, max(1, side // 2)))
    if starts[-1] != last:
        starts.append(last)
    return starts


def find_detail_crops(added: Image.Image, removed: Image.Image, box: Box, side: int) -> list[Box]:
    """Return every overlapping window containing changed pixels, in descending change size."""
    changed = ImageChops.lighter(added.crop(box), removed.crop(box))
    width, height = changed.size
    left, top, _, _ = box
    details = []
    for y in detail_starts(height, side):
        for x in detail_starts(width, side):
            right, bottom = min(x + side, width), min(y + side, height)
            count = changed.crop((x, y, right, bottom)).histogram()[255]
            if count:
                details.append((count, (left + x, top + y, left + right, top + bottom)))
    # Prioritize the biggest visible changes while retaining every crop that has evidence.
    return [detail for _, detail in sorted(details, key=lambda item: item[0], reverse=True)]

def draw_change_boxes(
    comparison: Image.Image, boxes: list[Box], *, labels: list[str] | None = None
) -> Image.Image:
    """Return a copy of the overlay with outlines and optional labels in box order."""
    boxed = comparison.copy()
    drawing = ImageDraw.Draw(boxed)
    label_scale = max(1.0, boxed.width / LABEL_REFERENCE_WIDTH) if labels else 1.0
    for left, top, right, bottom in boxes:
        drawing.rectangle((left, top, right - 1, bottom - 1), outline=BOX_COLOR, width=round(2 * label_scale))

    if labels is None:
        return boxed

    font = ImageFont.load_default(size=round(21 * label_scale))
    label_padding = round(4 * label_scale)
    gap = label_padding

    def label_overlap(area: Box) -> tuple[int, int]:
        """Prefer covering fewer colored changes, then fewer dark marks and labels."""
        overlay_pixels = np.asarray(comparison.crop(area).convert("RGB"))
        changed_pixels = np.count_nonzero(overlay_pixels[:, :, 0] != overlay_pixels[:, :, 1])
        dark_pixels = np.count_nonzero(np.asarray(boxed.crop(area).convert("L")) < 224)
        return changed_pixels, dark_pixels

    for (left, top, right, bottom), label in zip(boxes, labels, strict=True):
        text_left, text_top, text_right, text_bottom = drawing.textbbox((0, 0), label, font=font)
        label_width = text_right - text_left + 2 * label_padding
        label_height = text_bottom - text_top + 2 * label_padding
        positions = (
            (left, top - gap - label_height),
            (right + gap, top),
            (left - gap - label_width, top),
            (left, bottom + gap),
            (right - label_width, top - gap - label_height),
            (right + gap, bottom - label_height),
            (left - gap - label_width, bottom - label_height),
            (right - label_width, bottom + gap),
            (right + gap, (top + bottom) // 2),
            (left - gap - label_width, (top + bottom) // 2),
        )
        candidates = []
        for x, y in positions:
            x = max(0, min(x, boxed.width - label_width))
            y = max(0, min(y, boxed.height - label_height))
            candidates.append((x, y, x + label_width, y + label_height))

        x, y, label_right, label_bottom = min(candidates, key=label_overlap)
        drawing.rectangle((x, y, label_right - 1, label_bottom - 1), fill=BOX_COLOR)
        text_position = (x + label_padding - text_left, y + label_padding - text_top)
        drawing.text(text_position, label, font=font, fill="white")

    return boxed
