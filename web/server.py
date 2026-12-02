from contextlib import asynccontextmanager
import json
import math
import os
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
from xml.sax.saxutils import escape as xml_escape

# Ensure Handrwitten/ takes import precedence over ROOT_DIR
ROOT_DIR = Path(__file__).resolve().parent.parent
HANDWRITTEN_DIR = ROOT_DIR / "Handrwitten"
if str(HANDWRITTEN_DIR) not in sys.path:
    sys.path.insert(0, str(HANDWRITTEN_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from hws.pretrained_model import PretrainedGravesSynthesis
from hws.render import (
    InkStyle,
    X,
    Y,
    _variable_width_paths,
    bounding_box,
    path_data,
    split_strokes,
)
from web.markup import DocumentSpec, LineSpec, SYNTAX_REFERENCE, parse_markup

@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="AR Handwriting Synthesis API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Style Seeds matching Calligrapher.ai presets
STYLE_MAP = {
    "-": None,       # Random / unconditioned
    "random": None,
    "1": 44,
    "2": 54,
    "3": 23,
    "4": 1,
    "5": 19,
    "6": 6,
    "7": 30,
    "8": 11,
    "9": 21,
}

# Global model instance and cached IAM writer primes
model: Optional[PretrainedGravesSynthesis] = None
WRITER_PRIMES: Dict[str, Dict[str, Any]] = {}


def _load_writer_primes() -> Dict[str, Dict[str, Any]]:
    styles_dir = HANDWRITTEN_DIR / "datas" / "styles"
    meta_path = styles_dir / "iam_primes.json"
    npz_path = styles_dir / "iam_primes.npz"
    primes: Dict[str, Dict[str, Any]] = {}
    if not (meta_path.is_file() and npz_path.is_file()):
        return primes
    with open(meta_path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    npz_data = np.load(npz_path)
    for entry in entries:
        key = str(entry["key"])
        if key not in npz_data.files:
            continue
        record = {
            "key": key,
            "writer_id": str(entry["writer_id"]),
            "form_id": str(entry["form_id"]),
            "text": str(entry["text"]),
            "points": npz_data[key].astype(np.float32),
        }
        for alias in (key, record["writer_id"], record["form_id"]):
            primes[alias.lower()] = record
    return primes


def load_model():
    global model, WRITER_PRIMES
    WRITER_PRIMES = _load_writer_primes()
    checkpoint_dir = HANDWRITTEN_DIR / "checkpoints" / "pretrained"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Pretrained Graves checkpoint on {device}...")
    model = PretrainedGravesSynthesis(checkpoint_dir, device=device)
    print("Model loaded successfully!")


class SynthesisRequest(BaseModel):
    text: str = Field(default="Hello World!", max_length=4000)
    style: str = Field(default="9")
    legibility: float = Field(default=0.75, ge=0.0, le=2.5)  # Maps to bias (0 = unbiased)
    stroke_width: float = Field(default=1.25, ge=0.3, le=5.0)
    ruled: bool = Field(default=False)
    line_width_chars: int = Field(default=34, ge=12, le=80)


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(model.device) if model else None,
    }


@app.get("/api/syntax")
def syntax_reference():
    seen = set()
    prime_list = []
    for rec in WRITER_PRIMES.values():
        if rec["key"] in seen:
            continue
        seen.add(rec["key"])
        prime_list.append({
            "key": rec["key"],
            "writer_id": rec["writer_id"],
            "text": rec["text"],
        })
    return {
        "syntax": SYNTAX_REFERENCE,
        "primes": sorted(prime_list, key=lambda r: r["key"]),
    }


def _resolve_seed(style_token: str) -> Optional[int]:
    key = str(style_token).strip().lower()
    if key in ("-", "random"):
        return None
    if key in STYLE_MAP:
        return STYLE_MAP[key]
    try:
        return int(key)
    except ValueError:
        return None


def _compute_point_colors(
    char_colors: List[str],
    char_map: np.ndarray,
    n_points: int,
    fallback_color: str,
) -> List[str]:
    if n_points == 0:
        return []
    if not char_colors or len(char_map) != n_points:
        return [fallback_color] * n_points
    max_idx = len(char_colors) - 1
    return [char_colors[max(0, min(max_idx, int(idx)))] for idx in char_map]


def _emit_line_elements(
    coords: np.ndarray,
    style: InkStyle,
    point_colors: List[str],
    transform: str,
    custom_width: bool,
) -> tuple[List[str], List[Dict[str, Any]]]:
    """Build synchronized SVG <path> tags and animation metadata for one line."""
    path_tags: List[str] = []
    stroke_records: List[Dict[str, Any]] = []
    width_attr = ' data-markup-width="1"' if custom_width else ""

    if len(coords) == 0:
        return path_tags, stroke_records

    if style.variable_width:
        var_paths = _variable_width_paths(coords, style)
        offset = 0
        seg_idx = 0
        for stk in split_strokes(coords):
            n = stk.shape[0]
            for i in range(n - 1):
                if seg_idx >= len(var_paths):
                    break
                d, w = var_paths[seg_idx]
                c = point_colors[offset + i] if offset + i < len(point_colors) else style.color
                seg_len = max(
                    3.0,
                    float(math.hypot(float(stk[i + 1, X] - stk[i, X]), float(stk[i + 1, Y] - stk[i, Y]))),
                )
                path_tags.append(
                    f'  <path class="handwriting-stroke" d="{d}" transform="{transform}" '
                    f'stroke="{c}" stroke-width="{w:.2f}" stroke-linecap="{style.linecap}" '
                    f'stroke-linejoin="round" fill="none" data-markup-width="1"/>'
                )
                stroke_records.append({
                    "d": d,
                    "transform": transform,
                    "length": round(seg_len, 1),
                    "points": 2,
                    "color": c,
                    "strokeWidth": round(w, 2),
                })
                seg_idx += 1
            offset += n
        return path_tags, stroke_records

    offset = 0
    for stk in split_strokes(coords):
        n = stk.shape[0]
        stk_colors = point_colors[offset : offset + n] if point_colors else [style.color] * n
        offset += n
        if n == 0:
            continue

        # Split stroke along inline color changes while overlapping joint point cleanly
        spans: List[tuple[int, int, str]] = []
        run_start = 0
        cur_c = stk_colors[0] if stk_colors else style.color
        for idx in range(1, n):
            if stk_colors[idx] != cur_c:
                spans.append((run_start, min(n, idx + 1), cur_c))
                run_start = idx
                cur_c = stk_colors[idx]
        spans.append((run_start, n, cur_c))

        for s_start, s_end, col in spans:
            sub = stk[s_start:s_end]
            if len(sub) < 2 and len(stk) >= 2:
                continue
            d = path_data(sub, bezier=style.bezier)
            if not d:
                continue
            diffs = np.diff(sub[:, :2], axis=0)
            seg_len = float(np.sum(np.sqrt(np.sum(diffs**2, axis=1)))) if len(sub) > 1 else 6.0
            path_tags.append(
                f'  <path class="handwriting-stroke" d="{d}" transform="{transform}" '
                f'stroke="{col}" stroke-width="{style.width:.2f}" stroke-linecap="{style.linecap}" '
                f'stroke-linejoin="round" fill="none"{width_attr}/>'
            )
            stroke_records.append({
                "d": d,
                "transform": transform,
                "length": max(4.0, round(seg_len, 1)),
                "points": len(sub),
                "color": col,
                "strokeWidth": round(style.width, 2),
            })

    return path_tags, stroke_records


def _build_paper_furniture(
    doc: DocumentSpec,
    page_w: float,
    page_h: float,
    margin_top: float,
    margin_left: float,
    num_slots: int,
) -> List[str]:
    elems: List[str] = [
        f'  <rect x="0" y="0" width="{page_w:.2f}" height="{page_h:.2f}" fill="{doc.background}"/>'
    ]
    if doc.grid_spacing > 0:
        step = doc.grid_spacing
        x = step
        while x < page_w:
            elems.append(
                f'  <line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{page_h:.1f}" '
                f'stroke="{doc.grid_color}" stroke-width="0.6"/>'
            )
            x += step
        y = step
        while y < page_h:
            elems.append(
                f'  <line x1="0" y1="{y:.1f}" x2="{page_w:.1f}" y2="{y:.1f}" '
                f'stroke="{doc.grid_color}" stroke-width="0.6"/>'
            )
            y += step

    if doc.ruled:
        n_rules = max(num_slots, int((page_h - margin_top - 24.0) // doc.line_height) + 1)
        for idx in range(n_rules):
            ry = margin_top + idx * doc.line_height
            if ry > page_h - 14.0:
                break
            elems.append(
                f'  <line x1="0" y1="{ry:.1f}" x2="{page_w:.1f}" y2="{ry:.1f}" '
                f'stroke="{doc.rule_color}" stroke-width="0.9"/>'
            )

    if doc.margin_rule:
        mx = max(24.0, margin_left - 16.0)
        elems.append(
            f'  <line x1="{mx:.1f}" y1="0" x2="{mx:.1f}" y2="{page_h:.1f}" '
            f'stroke="{doc.margin_rule_color}" stroke-width="1.1"/>'
        )
        if doc.double_margin:
            elems.append(
                f'  <line x1="{mx - 4.0:.1f}" y1="0" x2="{mx - 4.0:.1f}" y2="{page_h:.1f}" '
                f'stroke="{doc.margin_rule_color}" stroke-width="0.75"/>'
            )

    return elems


@app.post("/api/synthesize")
def synthesize(req: SynthesisRequest):
    if not model:
        raise HTTPException(status_code=503, detail="Model is loading or unavailable")

    raw_text = req.text.strip()
    if not raw_text:
        return {
            "svg": '<svg viewBox="0 0 1000 400" xmlns="http://www.w3.org/2000/svg"></svg>',
            "strokes": [],
            "viewBox": "0 0 1000 400",
            "lines_count": 0,
            "points_count": 0,
            "has_markup": False,
        }

    doc = parse_markup(
        raw_text,
        default_style=req.style,
        default_bias=req.legibility,
        default_width=req.stroke_width,
        default_ruled=req.ruled,
        default_wrap_cols=req.line_width_chars,
    )

    if not doc.lines:
        return {
            "svg": f'<svg viewBox="0 0 900 400" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="{doc.background}"/></svg>',
            "strokes": [],
            "viewBox": "0 0 900 400",
            "lines_count": 0,
            "points_count": 0,
            "has_markup": doc.has_markup,
        }

    synthesized: List[tuple[LineSpec, np.ndarray, List[str]]] = []
    total_points = 0

    for idx, line_spec in enumerate(doc.lines):
        if line_spec.is_blank or not line_spec.text.strip():
            synthesized.append((line_spec, np.zeros((0, 4), dtype=np.float32), []))
            continue

        if line_spec.seed is not None:
            line_seed = line_spec.seed
        else:
            style_seed = _resolve_seed(line_spec.style)
            line_seed = (style_seed + idx * 7) if style_seed is not None else None

        prime_text = None
        prime_points = None
        if line_spec.prime:
            prime_rec = WRITER_PRIMES.get(line_spec.prime.strip().lower())
            if prime_rec:
                prime_text = prime_rec["text"]
                prime_points = prime_rec["points"]

        try:
            coords, char_map = model.generate_with_alignment(
                text=line_spec.text,
                bias=line_spec.bias,
                max_steps=max(1800, len(line_spec.text) * 75),
                seed=line_seed,
                temp=line_spec.temp,
                prime_text=prime_text,
                prime_points=prime_points,
            )
            if abs(line_spec.scale - 1.0) > 1e-3 and len(coords) > 0:
                coords = coords.copy()
                coords[:, :2] *= line_spec.scale
            pcolors = _compute_point_colors(
                line_spec.char_colors,
                char_map,
                len(coords),
                line_spec.ink_color,
            )
            synthesized.append((line_spec, coords, pcolors))
            total_points += len(coords)
        except Exception as exc:
            print(f"Error on line {idx} '{line_spec.text}': {exc}")
            synthesized.append((line_spec, np.zeros((0, 4), dtype=np.float32), []))

    num_lines = len(synthesized)
    first_spec = synthesized[0][0]
    first_coords = synthesized[0][1]

    # Use tightly fitted Calligrapher.ai studio frame for un-furnished single lines
    use_single_frame = (
        num_lines == 1
        and len(first_coords) > 0
        and not doc.margin_rule
        and not doc.double_margin
        and doc.grid_spacing <= 0
        and doc.background.lower() == "#ffffff"
        and first_spec.label is None
        and first_spec.align == "left"
        and abs(first_spec.indent) < 1e-3
    )

    if use_single_frame:
        min_x, min_y, max_x, max_y = bounding_box(first_coords)
        w_span = max(60.0, max_x - min_x)
        h_span = max(35.0, max_y - min_y)
        pad_x = 34.0
        pad_y = 22.0
        canvas_w = math.ceil(w_span + pad_x * 2.0)
        canvas_h = math.ceil(h_span + pad_y * 2.0)
        shift_x = pad_x - min_x
        shift_y = pad_y + max_y
        transform = f"translate({shift_x:.2f}, {shift_y:.2f})"
        view_box = f"0 0 {canvas_w} {canvas_h}"

        style = InkStyle(
            color=first_spec.ink_color,
            width=first_spec.stroke_width,
            variable_width=first_spec.variable_width,
            width_contrast=first_spec.width_contrast,
            bezier=True,
        )
        custom_w = abs(first_spec.stroke_width - req.stroke_width) > 1e-3 or first_spec.variable_width
        path_tags, strokes_info = _emit_line_elements(
            first_coords, style, synthesized[0][2], transform, custom_w
        )
        elems = [f'  <rect width="100%" height="100%" fill="{doc.background}"/>']
        if doc.ruled:
            elems.append(
                f'  <line x1="28" y1="{shift_y:.1f}" x2="{canvas_w - 28}" y2="{shift_y:.1f}" '
                f'stroke="{doc.rule_color}" stroke-width="0.9"/>'
            )
        elems.extend(path_tags)
        svg_content = f'<svg viewBox="{view_box}" xmlns="http://www.w3.org/2000/svg">\n' + "\n".join(elems) + "\n</svg>"
        return {
            "svg": svg_content,
            "strokes": strokes_info,
            "viewBox": view_box,
            "width": canvas_w,
            "height": canvas_h,
            "lines_count": 1,
            "points_count": total_points,
            "has_markup": doc.has_markup,
            "background": doc.background,
        }

    # Multi-line / page-styled composition mode with auto-expanding width (never clips)
    has_top_label = bool(synthesized and synthesized[0][0].label)
    margin_top = 88.0 if has_top_label else 74.0
    margin_left = 92.0 if (doc.margin_rule or doc.double_margin) else 56.0
    margin_right = 48.0

    max_needed_w = doc.page_width
    for line_spec, coords, _ in synthesized:
        if len(coords) == 0:
            continue
        min_x, _, max_x, _ = bounding_box(coords)
        span_x = max_x - min_x
        needed = margin_left + max(0.0, line_spec.indent) + span_x + margin_right + 16.0
        if needed > max_needed_w:
            max_needed_w = needed

    page_w = math.ceil(max_needed_w)
    page_h = math.ceil(max(440.0, margin_top + num_lines * doc.line_height + 64.0))
    avail_w = max(80.0, page_w - margin_left - margin_right)

    elems = _build_paper_furniture(doc, float(page_w), float(page_h), margin_top, margin_left, num_lines)
    strokes_info: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)

    for idx, (line_spec, coords, pcolors) in enumerate(synthesized):
        if len(coords) == 0:
            continue
        min_x, _, max_x, max_y = bounding_box(coords)
        content_w = max_x - min_x

        jx = float(rng.uniform(-2.2, 2.2) * doc.jitter_scale)
        jy = float(rng.uniform(-1.3, 1.3) * doc.jitter_scale)
        rot = float(rng.uniform(-0.32, 0.32) * doc.jitter_scale)

        if line_spec.align == "center":
            tx = margin_left + line_spec.indent + max(0.0, (avail_w - content_w) / 2.0) - min_x + jx * 0.4
            rot *= 0.4
        elif line_spec.align == "right":
            tx = (page_w - margin_right) - content_w - min_x + jx * 0.4
            rot *= 0.4
        else:
            tx = margin_left + line_spec.indent - min_x + jx

        ty = margin_top + idx * doc.line_height + jy

        if line_spec.label:
            label_y = ty - max(22.0, float(max_y) + 10.0)
            elems.append(
                f'  <text x="{margin_left + line_spec.indent:.2f}" y="{label_y:.2f}" '
                f'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif" '
                f'font-size="11.5" font-weight="600" fill="{doc.label_color}">'
                f'{xml_escape(line_spec.label)}</text>'
            )

        transform = f"translate({tx:.2f}, {ty:.2f})"
        if abs(rot) > 1e-3:
            transform += f" rotate({rot:.2f})"

        style = InkStyle(
            color=line_spec.ink_color,
            width=line_spec.stroke_width,
            variable_width=line_spec.variable_width,
            width_contrast=line_spec.width_contrast,
            bezier=True,
        )
        custom_w = abs(line_spec.stroke_width - req.stroke_width) > 1e-3 or line_spec.variable_width
        path_tags, line_records = _emit_line_elements(coords, style, pcolors, transform, custom_w)
        elems.extend(path_tags)
        strokes_info.extend(line_records)

    view_box = f"0 0 {page_w} {page_h}"
    svg_content = f'<svg viewBox="{view_box}" xmlns="http://www.w3.org/2000/svg">\n' + "\n".join(elems) + "\n</svg>"
    return {
        "svg": svg_content,
        "strokes": strokes_info,
        "viewBox": view_box,
        "width": page_w,
        "height": page_h,
        "lines_count": num_lines,
        "points_count": total_points,
        "has_markup": doc.has_markup,
        "background": doc.background,
    }


# Mount static assets
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    index_file = STATIC_DIR / "index.html"
    if index_file.is_file():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>AR Handwriting Studio</h1><p>Static index.html not found.</p>")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Starting AR Handwriting Studio Web Server on http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
