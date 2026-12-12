"""Write an offline browser view of the existing drawing comparison report."""

import json
import re
from pathlib import Path

from compare_plans import Box


REGION_HEADING = re.compile(r"^#(\d+)  (.+)$", re.MULTILINE)
PREVIEW_NAME = re.compile(r"\b(?:detail|template)-\d+(?:-\d+)?\.png\b")


def write_review_html(
    path: Path, report: str, boxes: list[Box], offset: tuple[int, int],
    confirmed_symbols: set[int] | None = None,
) -> None:
    """Link numbered report sections to page coordinates and local image evidence."""
    headings = list(REGION_HEADING.finditer(report))
    regions = []
    for index, (heading, box) in enumerate(zip(headings, boxes, strict=True)):
        number = int(heading[1])
        end = headings[index + 1].start() if index + 1 < len(headings) else len(report)
        notes = [line.strip() for line in report[heading.end():end].splitlines() if line.strip()]
        text = "Text changed from " in heading[2] or any(
            note.startswith((
                "Possible added labels", "Possible removed labels", "Possible added text", "Possible removed text",
            ))
            for note in notes
        )
        symbol = number in (confirmed_symbols or ()) or any(
            note.startswith(("Template candidates", "Before model candidates", "After model candidates"))
            for note in notes
        )
        previews = list(dict.fromkeys(name for note in notes for name in PREVIEW_NAME.findall(note)))
        notes = [note for note in notes if not note.startswith(("Detail (", "Template match preview:"))]
        regions.append({
            "number": number, "box": box, "summary": heading[2], "notes": notes,
            "evidence": text or symbol, "previews": previews,
        })
    intro = report[:headings[0].start()] if headings else report
    data = json.dumps({"regions": regions, "offset": offset, "intro": intro.strip()})
    # Keep PDF-derived text inside this data element, even if it contains HTML closing tags.
    path.write_text(REVIEW_HTML.replace("__REPORT_DATA__", data.replace("<", "\\u003c")), encoding="utf-8")


REVIEW_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>Drawing revision review</title>
<style>
:root { color-scheme: light; font: 15px/1.5 system-ui, sans-serif; color: #192b32; background: #f2f4f2; }
* { box-sizing: border-box; }
body { margin: 0; }
header { background: #183a3e; color: #fff; padding: 22px max(22px, 4vw); display: flex; gap: 16px; justify-content: space-between; align-items: center; }
h1 { font-size: clamp(1.35rem, 3vw, 2rem); margin: 0; letter-spacing: -.025em; }
header a { color: #e2f4ed; white-space: nowrap; }
main { max-width: 1500px; margin: 0 auto; padding: 24px; display: grid; grid-template-columns: minmax(220px, 300px) minmax(0, 1fr); gap: 20px; align-items: start; }
aside, article { background: #fff; border: 1px solid #d9e2de; border-radius: 10px; padding: 18px; }
aside { position: sticky; top: 16px; }
h2, h3 { margin: 0 0 10px; font-size: 1.15rem; }
p { margin: 0 0 12px; }
.muted { color: #50645e; }
.controls { display: grid; gap: 10px; margin: 12px 0; }
input[type=search], select { width: 100%; padding: 8px; border: 1px solid #9cadab; border-radius: 5px; color: inherit; background: #fff; font: inherit; }
label { display: block; font-weight: 550; }
nav { display: grid; grid-template-columns: minmax(0, 1fr); gap: 4px; max-height: 62vh; overflow: auto; }
nav button { min-width: 0; width: 100%; border: 0; border-left: 3px solid transparent; border-radius: 4px; background: #f5f7f5; text-align: left; padding: 9px; color: inherit; font: inherit; cursor: pointer; }
nav button[aria-current=true] { border-color: #28715f; background: #dff0e8; }
nav span { display: block; font-size: .83rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
:focus-visible { outline: 2px solid #18675a; outline-offset: 2px; }
.pictures { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
figure { min-width: 0; margin: 0; }
figcaption { margin: 4px 0; font-weight: 600; }
canvas, #detail-image { width: 100%; height: auto; display: block; border: 1px solid #d9e2de; border-radius: 4px; background: #fff; }
section, details { margin-top: 18px; }
ul { padding-left: 20px; }
li { margin-block: 4px; }
li button { border: 0; background: none; padding: 0 2px; text-decoration: underline; color: #18675a; font: inherit; cursor: pointer; }
summary { cursor: pointer; font-weight: 600; }
.map { position: relative; margin-top: 10px; }
.map img { display: block; width: 100%; }
#zone { position: absolute; border: 2px solid #d46613; min-width: 5px; min-height: 5px; pointer-events: none; box-shadow: 0 0 0 1px white; }
#detail-select { margin-bottom: 10px; }
[hidden] { display: none !important; }
@media (max-width: 700px) {
  main { display: block; padding: 12px; }
  aside { position: static; margin-bottom: 12px; }
  nav { max-height: 215px; }
}
</style>
</head>
<body>
<header><h1>Drawing revision review</h1><a href="changes.txt">Text report</a></header>
<main>
<aside aria-label="Change index">
  <h2>Candidate regions</h2>
  <p id="totals" class="muted"></p>
  <div class="controls">
    <label for="search">Find a change</label>
    <input id="search" type="search" placeholder="Region number or label">
    <label><input id="evidence" type="checkbox"> With text or symbol evidence</label>
  </div>
  <p id="matches" class="muted" role="status"></p>
  <nav id="list" aria-label="Matching change regions"></nav>
</aside>
<article>
  <p id="intro" class="muted" hidden></p>
  <p id="empty" hidden>No matching change regions.</p>
  <div id="selected" hidden>
    <h2 id="heading"></h2>
    <p id="summary"></p>
    <label><input id="context" type="checkbox" disabled> Show surrounding area</label>
    <div class="pictures">
      <figure><figcaption>Before</figcaption><canvas id="before" role="img" aria-label="Before crop"></canvas></figure>
      <figure><figcaption>After</figcaption><canvas id="after" role="img" aria-label="After crop"></canvas></figure>
    </div>
    <p id="image-error" hidden>Preview images could not be loaded. Keep this report with its output images.</p>
    <section id="notes-section" hidden><h3>Review evidence</h3><ul id="notes"></ul></section>
    <section id="details" hidden>
      <label for="detail-select">Detail preview</label><select id="detail-select"></select>
      <img id="detail-image" alt="Before, after and difference panels for the selected detail">
    </section>
    <details><summary>Location on drawing</summary>
      <div class="map"><img id="overview" src="comparison-boxes.png" alt="Drawing with all numbered changes"><span id="zone" aria-hidden="true"></span></div>
    </details>
  </div>
</article>
</main>
<script type="application/json" id="report-data">__REPORT_DATA__</script>
<script>
const get = id => document.getElementById(id);
const { regions, offset, intro } = JSON.parse(get("report-data").textContent);
const photos = ["before.png", "after.png"].map(path => new Promise((resolve, reject) => {
  const image = new Image();
  image.onload = () => resolve(image);
  image.onerror = reject;
  image.src = path;
}));
const images = Promise.all(photos).catch(() => null);
let active = Number(location.hash.slice(1));
get("totals").textContent = `${regions.length} candidates · ${regions.filter(row => row.evidence).length} with evidence`;
get("intro").hidden = !intro;
get("intro").textContent = intro;

// Draw one revision in the original page's coordinate system.
function paint(canvas, image, bounds, dx, dy, outline) {
  const [left, top, right, bottom] = bounds;
  const scale = Math.min(2, 640 / Math.max(right - left, bottom - top));
  canvas.width = Math.max(1, Math.round((right - left) * scale));
  canvas.height = Math.max(1, Math.round((bottom - top) * scale));
  const context = canvas.getContext("2d");
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, -(left + dx) * scale, -(top + dy) * scale,
                    image.naturalWidth * scale, image.naturalHeight * scale);
  if (outline) {
    const [x0, y0, x1, y1] = outline;
    context.strokeStyle = "#a54b16";
    context.lineWidth = 2;
    context.strokeRect((x0 - left) * scale, (y0 - top) * scale,
                       (x1 - x0) * scale, (y1 - y0) * scale);
  }
}

// Redraw the paired crops and map marker for the active candidate.
async function showCrops(region) {
  const pair = await images;
  if (region.number !== active) return;
  get("image-error").hidden = Boolean(pair);
  get("context").disabled = !pair;
  if (!pair) return;
  const [old, revision] = pair;
  const [x0, y0, x1, y1] = region.box;
  const width = old.naturalWidth, height = old.naturalHeight;
  const showContext = get("context").checked;
  const basePad = Math.max(24, Math.round(Math.max(x1 - x0, y1 - y0) / 12));
  const pad = showContext ? basePad * 3 : basePad;
  const bounds = [Math.max(0, x0 - pad), Math.max(0, y0 - pad),
                  Math.min(width, x1 + pad), Math.min(height, y1 + pad)];
  const outline = showContext ? region.box : null;
  paint(get("before"), old, bounds, 0, 0, outline);
  paint(get("after"), revision, bounds, ...offset, outline);
  Object.assign(get("zone").style, {
    left: `${100 * x0 / width}%`, top: `${100 * y0 / height}%`,
    width: `${100 * (x1 - x0) / width}%`, height: `${100 * (y1 - y0) / height}%`,
  });
}

// Populate the candidate details, then draw its two previews.
function show(region) {
  if (!region) return;
  get("heading").textContent = `Region #${region.number}`;
  get("summary").textContent = region.summary;
  const choices = region.previews.map(path => new Option(path, path));
  get("detail-select").replaceChildren(...choices);
  get("details").hidden = choices.length === 0;
  if (choices.length) get("detail-image").src = choices[0].value;
  get("notes").replaceChildren(...region.notes.map(note => {
    const item = document.createElement("li");
    const preview = region.previews.find(path => note.includes(`(${path})`));
    item.textContent = preview ? note.replace(` (${preview})`, "") : note;
    if (preview) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = "View detail";
      button.onclick = () => {
        get("detail-select").value = preview;
        get("detail-image").src = preview;
        get("details").scrollIntoView({block: "nearest"});
      };
      item.append(" ", button);
    }
    return item;
  }));
  get("notes-section").hidden = region.notes.length === 0;
  showCrops(region);
}

function select(region) {
  active = region.number;
  location.hash = String(active);
  for (const button of get("list").children) {
    button.setAttribute("aria-current", String(Number(button.dataset.number) === active));
  }
  show(region);
}

function render() {
  const query = get("search").value.trim().toLowerCase();
  const lookup = query.match(/^#?(\\d+)$/);
  const filtered = regions.filter(row =>
    (!get("evidence").checked || row.evidence) &&
    (lookup ? row.number === Number(lookup[1]) :
      `${row.summary} ${row.notes.join(" ")}`.toLowerCase().includes(query)));
  const current = filtered.find(row => row.number === active) || filtered[0];
  active = current?.number;
  get("selected").hidden = !current;
  get("empty").hidden = Boolean(current) || regions.length === 0;
  get("matches").textContent = regions.length ? `${filtered.length} shown` : "";
  get("list").replaceChildren(...filtered.map(row => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.number = row.number;
    button.setAttribute("aria-current", String(row.number === active));
    const number = document.createElement("strong");
    number.textContent = `#${row.number}`;
    const summary = document.createElement("span");
    summary.textContent = row.summary;
    button.append(number, summary);
    button.onclick = () => select(row);
    return button;
  }));
  show(current);
}

get("search").addEventListener("input", render);
get("evidence").addEventListener("change", render);
// Switch crop bounds without resetting the selected detail or candidate.
get("context").addEventListener("change", () => {
  const region = regions.find(row => row.number === active);
  if (region) showCrops(region);
});
get("detail-select").addEventListener("change", event => { get("detail-image").src = event.target.value; });
render();
</script>
</body>
</html>
"""
