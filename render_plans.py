"""Render drawing PDF pages to PNG files."""

from contextlib import closing
from pathlib import Path

import pypdfium2 as pdfium


PROJECT_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_DIR / "samples"
OUTPUT_DPI = 144


def render_page(pdf_path: Path, output_path: Path) -> None:
    """Save the first page of the source PDF as a PNG at the output path."""
    with pdfium.PdfDocument(pdf_path) as document:
        with closing(document[0]) as page:
            # PDFium uses a scale of 1 for 72 dpi.
            with closing(page.render(scale=OUTPUT_DPI / 72)) as bitmap:
                bitmap.to_pil().save(output_path)
