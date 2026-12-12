"""Identify engineering components in drawing revisions with the local Qwen model."""

from base64 import b64encode
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from scipy import ndimage

from compare_plans import Box, pad_box
from render_plans import PROJECT_DIR


QWEN_DIR = PROJECT_DIR / "models" / "qwen"
QWEN_COMMAND = QWEN_DIR / "runtime" / "llama-mtmd-cli"
QWEN_SERVER = QWEN_DIR / "runtime" / "llama-server"
QWEN_MODEL = QWEN_DIR / "model.gguf"
QWEN_PROJECTOR = QWEN_DIR / "projector.gguf"
SYMBOL_PADDING = 14
SYMBOL_SCALE = 6
MAX_IMAGE_SIDE = 1024
MAX_IMAGE_TOKENS = 384
MODEL_TIMEOUT = 240
PROMPT_START = (
    "Review two revisions of a civil engineering drawing. Image 1 is the legend, "
    "image 2 is the before crop, and image 3 is the after crop. Use the legend as a reference only. "
)
PROMPT_END = (
    "Return JSON with two keys, before and after, each listing the component names. "
    "Use [] for a crop clearly without a component symbol and null when the evidence is insufficient."
)
DETAIL_PROMPT = PROMPT_START + (
    "Independently identify the visible component symbols in each crop. Use the matching legend "
    "name when the geometry matches. A small unlabelled symbol can match by shape alone. "
    "Ignore legend rows, tables, and notes even if they appear inside a crop. "
    "Count each visible symbol once. Drawing text and ordinary linework alone are insufficient evidence. "
    "Prefer null over guessing if the crop is too dense or unclear. "
) + PROMPT_END
OVERVIEW_PROMPT = PROMPT_START + (
    "Look for individual physical components actually drawn on the site plan in each crop. "
    "Use a legend name only when its symbol matches geometry you can see on the plan itself. "
    "Ignore all legend rows, tables, and notes even if they appear inside a crop. "
    "Names, elevation labels, boundary lines, and other drafting marks alone do not prove a component exists. "
    "Count each visible component once. Prefer null over guessing if the crop is too dense or unclear. "
) + PROMPT_END
COMPONENT_LIST = {"type": ["array", "null"], "items": {"type": "string"}}
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"before": COMPONENT_LIST, "after": COMPONENT_LIST},
    "required": ["before", "after"],
    "additionalProperties": False,
}
ComponentReadings = tuple[list[str] | None, list[str] | None]


def qwen_options() -> list[str]:
    """Return shared local model paths and bounds for CPU inference."""
    return [
        "-m", str(QWEN_MODEL), "--mmproj", str(QWEN_PROJECTOR),
        "--no-mmproj-offload", "-ngl", "0", "-c", "4096", "-t", "4",
        "--image-max-tokens", str(MAX_IMAGE_TOKENS),
    ]


@contextmanager
def qwen_session(legend: Path | None) -> Iterator[str | None]:
    """Keep one loopback model process per report and fall back to the CLI when unavailable."""
    if legend is None or not all(path.is_file() for path in (QWEN_SERVER, QWEN_MODEL, QWEN_PROJECTOR, legend)):
        yield None
        return

    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        process = subprocess.Popen(
            [str(QWEN_SERVER), *qwen_options(), "--host", "127.0.0.1", "--port", str(port), "--parallel", "1"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        yield None
        return

    address = f"http://127.0.0.1:{port}"
    url = None
    try:
        deadline = monotonic() + 90
        while process.poll() is None and monotonic() < deadline:
            try:
                with urlopen(f"{address}/health", timeout=1) as response:
                    if json.load(response).get("status") == "ok":
                        url = address
                        break
            except (OSError, ValueError):
                sleep(0.25)
        if url is not None:
            yield url
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if url is None:
        yield None


def query_qwen(images: list[Path], server_url: str | None, prompt: str) -> str:
    """Send the same images and JSON format to the persistent server or the CLI."""
    if server_url is None:
        command = [
            str(QWEN_COMMAND), *qwen_options(), "-n", "128", "--temp", "0", "--seed", "42",
            "--image", ",".join(str(path) for path in images),
            "--json-schema", json.dumps(RESPONSE_SCHEMA), "-p", prompt,
        ]
        return subprocess.run(command, check=True, capture_output=True, text=True, timeout=MODEL_TIMEOUT).stdout

    content = []
    for path in images:
        encoded = b64encode(path.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
    content.append({"type": "text", "text": prompt})
    data = {
        "messages": [{"role": "user", "content": content}], "temperature": 0, "seed": 42, "max_tokens": 128,
        "response_format": {"type": "json_schema", "schema": RESPONSE_SCHEMA},
    }
    request = Request(f"{server_url}/v1/chat/completions", json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=MODEL_TIMEOUT) as response:
        answer = json.load(response)["choices"][0]["message"]["content"]
    return answer if isinstance(answer, str) else ""


def parse_component_readings(output: str) -> ComponentReadings:
    """Read the model's before and after lists, using None for unreadable results."""
    try:
        response = json.loads(output)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(response, dict) or response.keys() != {"before", "after"}:
        return None, None

    before, after = response["before"], response["after"]
    for names in (before, after):
        if names is not None and (
            not isinstance(names, list) or any(not isinstance(name, str) or not name.strip() for name in names)
        ):
            return None, None
    return before, after


def erase_word_ink(crop: Image.Image, crop_box: Box, word_boxes: list[Box]) -> Image.Image:
    """Remove isolated ink touching OCR words while preserving strokes extending beyond them."""
    if not word_boxes:
        return crop

    pixels = np.asarray(crop.convert("L")).copy()
    labels, _ = ndimage.label(pixels < 255, structure=np.ones((3, 3)))
    ink_boxes = ndimage.find_objects(labels)
    crop_left, crop_top, _, _ = crop_box
    for left, top, right, bottom in word_boxes:
        margin = bottom - top
        left -= crop_left
        right -= crop_left
        top -= crop_top
        bottom -= crop_top
        word_ink = labels[max(0, top):max(0, bottom), max(0, left):max(0, right)]
        for label in np.unique(word_ink):
            if label == 0:
                continue
            rows, columns = ink_boxes[label - 1]
            # OCR can locate only part of a glyph. Follow its ink, up to one word height beyond the OCR box.
            if (
                left - margin <= columns.start and columns.stop <= right + margin
                and top - margin <= rows.start and rows.stop <= bottom + margin
            ):
                ink = pixels[rows, columns]
                ink[labels[rows, columns] == label] = 255
    return Image.fromarray(pixels)


def read_components(
    before: Image.Image, after: Image.Image, box: Box, legend_path: Path | None,
    text_boxes: tuple[list[Box], list[Box]] | None = None,
    *, server_url: str | None = None, from_large_region: bool = False,
) -> ComponentReadings:
    """Read two crops, using stricter legend guidance for a detail selected from a large region."""
    if legend_path is None or not legend_path.is_file() or (server_url is None and not all(
        path.is_file() for path in (QWEN_COMMAND, QWEN_MODEL, QWEN_PROJECTOR)
    )):
        return None, None

    symbol_box = pad_box(box, before.size, x_padding=SYMBOL_PADDING, y_padding=0)
    before_words, after_words = text_boxes if text_boxes is not None else ([], [])
    source_side = max(symbol_box[2] - symbol_box[0], symbol_box[3] - symbol_box[1])
    scale = min(SYMBOL_SCALE, MAX_IMAGE_SIDE / source_side)
    limited_view = from_large_region or scale < 1

    with TemporaryDirectory(prefix="drawing-symbol-") as directory:
        crop_paths = []
        blank_crops = []
        for revision, image, word_boxes in (("before", before, before_words), ("after", after, after_words)):
            # OCR words are already reported and should not be mistaken for symbol geometry.
            crop = erase_word_ink(image.crop(symbol_box), symbol_box, word_boxes)
            blank_crops.append(crop.convert("L").getextrema() == (255, 255))
            size = tuple(max(1, round(length * scale)) for length in crop.size)
            crop_path = Path(directory) / f"{revision}.png"
            crop.resize(size, Image.Resampling.BICUBIC).save(crop_path)
            crop_paths.append(crop_path)

        if all(blank_crops):
            return [], []

        try:
            prompt = OVERVIEW_PROMPT if limited_view else DETAIL_PROMPT
            output = query_qwen([legend_path, *crop_paths], server_url, prompt)
        except (OSError, subprocess.SubprocessError, KeyError, IndexError, ValueError, TypeError):
            return None, None

    old_names, new_names = parse_component_readings(output)
    # A blank crop is known empty. A partial or reduced view may hide symbols elsewhere in its region.
    if limited_view:
        old_names = old_names or None
        new_names = new_names or None
    return [] if blank_crops[0] else old_names, [] if blank_crops[1] else new_names


def describe_component_changes(readings: ComponentReadings) -> str:
    """Report count changes, unchanged counts, or an unconfirmed comparison."""
    before, after = readings
    if before is None or after is None:
        return "Component change could not be confirmed."

    before_names = [" ".join(name.split()) for name in before]
    after_names = [" ".join(name.split()) for name in after]
    before_counts = Counter(name.casefold() for name in before_names)
    after_counts = Counter(name.casefold() for name in after_names)
    display_names = {name.casefold(): name for name in [*before_names, *after_names]}
    changes = []
    for direction, counts in (("added", after_counts - before_counts), ("removed", before_counts - after_counts)):
        for name, count in sorted(counts.items()):
            quantity = f" ({count})" if count > 1 else ""
            changes.append(f"{display_names[name]} {direction}{quantity}.")
    return " ".join(changes) or "No component change detected."
