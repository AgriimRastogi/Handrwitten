"""Diagnostic script to inspect each line of normal paragraph individually."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "Handrwitten"))

import numpy as np
import torch
from hws.pretrained_model import PretrainedGravesSynthesis
from hws.render import render_line, InkStyle
from playwright.sync_api import sync_playwright

lines = [
    "Handwriting synthesis transforms digital",
    "text into natural human script.",
    "Every curve, ligature, and slant reflects",
    "the physical momentum",
    "of a pen moving across paper. This",
    "generative model balances",
    "smooth cursive flow with crisp letter",
    "clarity, creating authentic",
    "notes that feel truly personal and alive."
]

model_path = REPO_ROOT / "Handrwitten" / "checkpoints" / "pretrained"
model = PretrainedGravesSynthesis(model_path, bias=1.0)

diag_dir = REPO_ROOT / "outputs" / "diag_lines"
diag_dir.mkdir(parents=True, exist_ok=True)
style = InkStyle(color="#0f172a", width=1.6, bezier=True)

print("Synthesizing and inspecting each line...")
for i, line in enumerate(lines, start=1):
    # Search for a valid seed among seeds 0..15
    clean_text = line.strip()
    seeds_tried = []
    found_seed = None
    best_c = None
    
    # Let's test with candidate search enabled (seed=None)
    c_auto = model.generate(line, seed=None)
    w_span = c_auto[:, 0].max() - c_auto[:, 0].min() if len(c_auto) > 0 else 0
    h_span = c_auto[:, 1].max() - c_auto[:, 1].min() if len(c_auto) > 0 else 0
    
    svg = render_line(c_auto, style=style)
    svg_file = diag_dir / f"line_{i:02d}.svg"
    svg_file.write_text(svg, encoding="utf-8")
    
    print(f"Line {i:2d} (auto search): '{line}' -> {len(c_auto)} pts | w_span={w_span:.1f}, h_span={h_span:.1f}")

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 900, "height": 220})
    for i in range(1, len(lines) + 1):
        svg_file = diag_dir / f"line_{i:02d}.svg"
        png_file = diag_dir / f"line_{i:02d}.png"
        page.goto(f"file:///{svg_file.resolve().as_posix()}")
        page.screenshot(path=str(png_file))
    b.close()

print("All individual lines captured to outputs/diag_lines/!")
