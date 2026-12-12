"""Find candidate engineering symbols using image templates supplied from a legend."""

import numpy as np
from PIL import Image
from scipy import ndimage, signal

from compare_plans import Box


MIN_TEMPLATE_SCORE = 0.70
SymbolMatch = tuple[Box, float]


def find_template_matches(image: Image.Image, template: Image.Image) -> list[SymbolMatch]:
    """Return local boxes and correlation scores for distinct matches at the supplied scale."""
    if template.width > image.width or template.height > image.height:
        return []

    pixels = np.asarray(image.convert("L"), dtype=np.float64) / 255
    pattern = np.asarray(template.convert("L"), dtype=np.float64) / 255
    pattern -= pattern.mean()
    pattern_energy = np.sum(pattern ** 2)
    if pattern_energy == 0:
        return []

    # Center and normalize every window so dark or light backgrounds do not dominate matching.
    window = np.ones(pattern.shape)
    totals = signal.correlate(pixels, window, mode="valid")
    energy = signal.correlate(pixels ** 2, window, mode="valid") - totals ** 2 / pattern.size
    denominator = np.sqrt(np.maximum(energy, 0) * pattern_energy)
    numerator = signal.correlate(pixels, pattern, mode="valid")
    scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-6)

    height, width = pattern.shape
    nearby = ndimage.maximum_filter(scores, size=(max(1, height // 2), max(1, width // 2)))
    peaks = np.argwhere((scores >= MIN_TEMPLATE_SCORE) & (scores == nearby))
    peaks = sorted(peaks, key=lambda position: scores[tuple(position)], reverse=True)
    matches: list[SymbolMatch] = []
    for row, column in peaks:
        x, y = int(column), int(row)
        if any(abs(x - box[0]) < width / 2 and abs(y - box[1]) < height / 2 for box, _ in matches):
            continue
        matches.append(((x, y, x + width, y + height), float(np.clip(scores[y, x], -1, 1))))
    return matches
