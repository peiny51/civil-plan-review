# Civil Plan Review

Compare two revisions of a civil engineering drawing. Civil Plan Review
highlights added and removed drawing marks, groups nearby changes, and
generates an offline report with side-by-side crops and OCR evidence.

![Numbered change regions on the synthetic C-101 drawing](docs/c101-comparison.png)

## Quick start

Install Python 3.10 or newer and Tesseract. On macOS, install Tesseract with
`brew install tesseract`. From the repository root, run:

```sh
python3 -m pip install .
python3 read_changes.py
```

Open `output/C-101/review.html` after the run. The included synthetic PDFs
exercise a pipe diameter change from 300 mm to 375 mm, an added manhole symbol,
and a revision label change from A to B. Basic comparison and OCR run locally on
the CPU. Component names are available when optional recognition is configured.

## Review a drawing

Edit `BEFORE_PDF`, `AFTER_PDF`, and `OUTPUT_DIR` at the top of
`read_changes.py`. Each input should be a PDF of the same drawing sheet. The
pipeline renders the first page of each PDF, compares the images, and examines
candidate regions with Tesseract.

- `review.html` contains the searchable change list and side-by-side crops.
  Use **Show surrounding area** to view more context around the selected box.
- `comparison-boxes.png` shows all numbered candidates on the revised drawing.
- `changes.txt` contains the same review findings in plain text.

Keep the HTML and its images together. Generated reports are written to
`output/`.

## Optional component recognition

To use local Qwen, place compatible `model.gguf` and `projector.gguf` files in
`models/qwen/`. Put the llama.cpp multimodal runtime and its libraries under
`models/qwen/runtime/`. Set `SYMBOL_LEGEND` to the drawing's legend image.
With `SYMBOL_LEGEND = None`, the project can look for a ruled legend in the
drawings and use template matching.

## Limitations

The report lists candidate regions for human review. Very small or low-contrast
edits can be missed. OCR and symbol matches can require confirmation.
