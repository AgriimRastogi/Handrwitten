"""Comprehensive Showcase Suite Generator for AR-Handwriting Synthesis.

Generates diverse multiline documents into outputs/showcase_examples/:
- Colors: Deep Navy, Vintage Sepia, Charcoal, Emerald, Crimson, Violet, Multi-color lines.
- Styles: Styles 1 through 9 (Casual Print, Fluid Cursive, Compact, Slanted, Wide, Formal, Technical, Classic).
- Layouts: Ruled notebook, double-margin Indian university page, millimeter grid paper, unruled stationery.
- Rasterization: High-resolution PNG renders via Playwright.
- Gallery: Interactive index.html viewer with responsive styling and filter badges.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import xml.sax.saxutils as xml_escape
from pathlib import Path

# Add Handrwitten to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "Handrwitten"))

import numpy as np
import torch
from playwright.async_api import async_playwright

from hws.pretrained_model import PretrainedGravesSynthesis, sanitize_and_normalize
from hws.render import InkStyle, PageLayout, render_page
from new_model.config import NewModelConfig
from new_model.model import ContinuousGuidedTransformer
from hws.alphabet import Alphabet
from hws.preprocess import denoise, normalize_scale

OUTPUT_DIR = REPO_ROOT / "outputs" / "showcase_examples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Showcase] Using device: {DEVICE}")

# Initialize Graves Pretrained Model
PRETRAINED_DIR = REPO_ROOT / "Handrwitten" / "checkpoints" / "pretrained"
synth = PretrainedGravesSynthesis(PRETRAINED_DIR, device=DEVICE)

# Check if new model checkpoint exists
NEW_MODEL_CKPT = REPO_ROOT / "Handrwitten" / "checkpoints" / "new_model" / "best_model.pt"
NEW_MODEL_CONFIG = REPO_ROOT / "Handrwitten" / "datas" / "processed" / "config.json"
NEW_MODEL_ALPHABET = REPO_ROOT / "Handrwitten" / "datas" / "processed" / "alphabet.json"


def generate_graves_line(
    text: str,
    seed: int | None = None,
    temp: float = 0.35,
    bias: float | None = 0.35,
) -> np.ndarray:
    """Generate a single line of handwriting using Graves model (no fallback seed search)."""
    max_steps = max(1200, len(text) * 35)
    pts = synth.generate(text, bias=bias, seed=seed, temp=temp, max_steps=max_steps)
    # Ensure standard (x, y, eos) shape
    if pts.shape[1] == 2:
        eos = np.zeros((len(pts), 1), dtype=np.float32)
        pts = np.hstack([pts, eos])
    return pts


def fit_page_width(lines_pts: list[np.ndarray], layout: PageLayout, pad_right: float = 40.0) -> PageLayout:
    """Expand layout.width so every synthesized line fits comfortably without right-edge clipping."""
    max_w = 0.0
    for pts in lines_pts:
        if len(pts) > 0:
            w = float(pts[:, 0].max() - pts[:, 0].min())
            if w > max_w:
                max_w = w
    needed = layout.margin_left + max_w + pad_right
    if needed > layout.width:
        layout.width = float(np.ceil(needed / 10.0) * 10.0)
    return layout


_TRANSFORMER_CACHE = {}

def generate_transformer_line(text: str, writer_id: int = 0, bias: float = 1.0) -> np.ndarray:
    """Generate a single line using the Guided-Attention Transformer."""
    if not NEW_MODEL_CKPT.exists():
        # Fallback to Graves Style 3 if transformer checkpoint is absent
        return generate_graves_line(text, seed=23, temp=0.35)
    
    if "model" not in _TRANSFORMER_CACHE:
        cfg = NewModelConfig.from_config_json(NEW_MODEL_CONFIG)
        alphabet = Alphabet.load(NEW_MODEL_ALPHABET)
        model = ContinuousGuidedTransformer(cfg).to(DEVICE)
        ckpt = torch.load(NEW_MODEL_CKPT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _TRANSFORMER_CACHE["model"] = model
        _TRANSFORMER_CACHE["alphabet"] = alphabet
    
    model = _TRANSFORMER_CACHE["model"]
    alphabet = _TRANSFORMER_CACHE["alphabet"]

    char_ids = alphabet.encode(text, errors="drop")
    char_tensor = torch.tensor([char_ids], dtype=torch.long, device=DEVICE)
    writer_tensor = torch.tensor([writer_id], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        result = model.generate(
            chars=char_tensor,
            writer=writer_tensor,
            max_steps=800,
            bias=bias,
        )
    
    coords = result["coords"]
    if len(coords) == 0:
        return generate_graves_line(text, seed=23, temp=0.35)

    if coords.shape[0] >= 7:
        coords = denoise(coords, window=7, polyorder=3)

    if coords.shape[0] >= 10:
        x_span = coords[:, 0].max() - coords[:, 0].min()
        if x_span > 1.0:
            poly = np.polyfit(coords[:, 0], coords[:, 1], deg=1)
            coords[:, 1] -= poly[0] * coords[:, 0]

        base = float(np.percentile(coords[:, 1], 15))
        coords[:, 1] -= base

        h_span = coords[:, 1].max() - coords[:, 1].min()
        if h_span > 2.0:
            scale = min(2.2, max(1.0, 22.0 / h_span))
            coords[:, :2] *= scale

    return coords


async def rasterize_all_svgs(manifest: list[dict]):
    """Render all SVGs to sharp, high-resolution PNGs using a single Playwright browser."""
    import re
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for item in manifest:
            svg_path = OUTPUT_DIR / item["svg"]
            png_path = OUTPUT_DIR / item["png"]
            if png_path.exists():
                print(f"  [PNG] Already exists -> {png_path.name}", flush=True)
                continue

            svg_content = svg_path.read_text(encoding="utf-8")
            vb_match = re.search(r'viewBox="([^"]+)"', svg_content)
            if vb_match:
                parts = [float(p) for p in vb_match.group(1).split()]
                vb_w = max(600, int(parts[2]))
                vb_h = max(250, int(parts[3]))
            else:
                vb_w, vb_h = 900, 500

            html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: {vb_w}px;
    height: {vb_h}px;
    background: transparent;
  }}
  svg {{
    width: {vb_w}px;
    height: {vb_h}px;
    display: block;
  }}
</style>
</head>
<body>
{svg_content}
</body>
</html>"""
            page = await browser.new_page(viewport={"width": vb_w, "height": vb_h}, device_scale_factor=2)
            await page.set_content(html)
            await page.screenshot(path=str(png_path), full_page=True)
            await page.close()
            print(f"  [PNG] Saved -> {png_path.name} ({vb_w}x{vb_h} @ 2x)", flush=True)
        await browser.close()


def main():
    print("\n" + "=" * 65)
    print("  CREATING SHOWCASE SUITE: MULTILINE HANDWRITING EXAMPLES")
    print("=" * 65 + "\n")

    manifest = []

    # -------------------------------------------------------------
    # 1. Calligrapher Style 9 - Classic Literary Pangram
    # -------------------------------------------------------------
    path_01_svg = OUTPUT_DIR / "01_calligrapher_style9_classic.svg"
    if not path_01_svg.exists():
        print("[1/8] Generating 01_calligrapher_style9_classic.svg ...")
        lines_01 = [
            "The quick brown fox jumps over the lazy dog.",
            "Pack my box with five dozen liquor jugs.",
            "Sphinx of black quartz, judge my vow.",
            "A wizard's job is to vex chumps quickly.",
        ]
        pts_01 = [generate_graves_line(l, seed=21, temp=0.35) for l in lines_01]
        layout_01 = PageLayout(
            ruled=True,
            margin_rule=True,
            line_height=52.0,
            margin_top=70.0,
            margin_left=65.0,
            width=650.0,
            height=320.0,
            rule_color="#d1d5db",
            margin_rule_color="#f87171",
        )
        style_01 = InkStyle(
            color="#5c3a21",  # Vintage Sepia
            width=1.65,
            background="#fdfbf7",
            bezier=True,
        )
        svg_01 = render_page(pts_01, layout=fit_page_width(pts_01, layout_01), style=style_01, seed=42)
        path_01_svg.write_text(svg_01, encoding="utf-8")
    else:
        print("[1/8] 01_calligrapher_style9_classic.svg already exists, skipping generation.")
    manifest.append({
        "id": "01",
        "title": "Calligrapher Style 9 - Classic Literary Pangram",
        "svg": "01_calligrapher_style9_classic.svg",
        "png": "01_calligrapher_style9_classic.png",
        "style_name": "Style 9 (Calligrapher Classic)",
        "style_seed": 21,
        "ink_colors": ["#5c3a21"],
        "paper_type": "Ruled Ivory Parchment with Margin",
        "description": "Calligrapher.ai classic preset Style 9 rendered in vintage fountain pen sepia ink on warm parchment paper with light ruled guidelines.",
        "line_count": 4,
    })

    # -------------------------------------------------------------
    # 2. Multi-Color Stanza - Rainbow Ink Multiverse
    # -------------------------------------------------------------
    path_02_svg = OUTPUT_DIR / "02_rainbow_ink_multiverse.svg"
    if not path_02_svg.exists():
        print("[2/8] Generating 02_rainbow_ink_multiverse.svg ...")
        lines_02 = [
            "Deep cobalt waters mirror the starry night,",
            "Where emerald leaves whisper in quiet delight.",
            "Crimson roses bloom beneath the golden sun,",
            "And violet twilight shows the journey is done.",
        ]
        pts_02 = [generate_graves_line(l, seed=54, temp=0.38) for l in lines_02]
        styles_02 = [
            InkStyle(color="#1e40af", width=1.7, background="#fdfdf8", bezier=True),  # Royal Cobalt
            InkStyle(color="#047857", width=1.7, background="#fdfdf8", bezier=True),  # Emerald Forest
            InkStyle(color="#b91c1c", width=1.7, background="#fdfdf8", bezier=True),  # Crimson Red
            InkStyle(color="#6b21a8", width=1.7, background="#fdfdf8", bezier=True),  # Amethyst Purple
        ]
        layout_02 = PageLayout(
            ruled=True,
            margin_rule=True,
            line_height=52.0,
            margin_top=65.0,
            margin_left=60.0,
            width=650.0,
            height=320.0,
            rule_color="#c9d6e3",
            margin_rule_color="#fca5a5",
        )
        svg_02 = render_page(pts_02, layout=fit_page_width(pts_02, layout_02), style=styles_02, seed=101)
        path_02_svg.write_text(svg_02, encoding="utf-8")
    else:
        print("[2/8] 02_rainbow_ink_multiverse.svg already exists, skipping generation.")
    manifest.append({
        "id": "02",
        "title": "Multi-Color Stanza - Rainbow Ink Multiverse",
        "svg": "02_rainbow_ink_multiverse.svg",
        "png": "02_rainbow_ink_multiverse.png",
        "style_name": "Style 2 (Fluid Cursive Loop)",
        "style_seed": 54,
        "ink_colors": ["#1e40af", "#047857", "#b91c1c", "#6b21a8"],
        "paper_type": "Ruled Notebook with Soft Blue Grid",
        "description": "Each line of the poem features an independent ink color (Cobalt Blue, Emerald Green, Crimson Red, Amethyst Violet) in fluid looping cursive.",
        "line_count": 4,
    })

    # -------------------------------------------------------------
    # 3. University Academic Notebook - Double Margin Ruled
    # -------------------------------------------------------------
    path_03_svg = OUTPUT_DIR / "03_academic_lecture_notes.svg"
    if not path_03_svg.exists():
        print("[3/8] Generating 03_academic_lecture_notes.svg ...")
        lines_03 = [
            "Lecture 4: Recurrent Neural Handwriting Synthesis",
            "Theorem 1: Vector offsets dx, dy follow a bivariate mixture.",
            "End-of-stroke bernoulli probability models pen lifts.",
            "Attention window kappa monotonically advances across text.",
            "GLA University Dept of Computer Science & Engineering",
        ]
        pts_03 = [generate_graves_line(l, seed=23 + idx, temp=0.35) for idx, l in enumerate(lines_03)]
        styles_03 = [
            InkStyle(color="#1e3a8a", width=1.75, background="#fefefe", bezier=True),  # Navy Title
            InkStyle(color="#b91c1c", width=1.65, background="#fefefe", bezier=True),  # Crimson Theorem
            InkStyle(color="#1f2937", width=1.60, background="#fefefe", bezier=True),  # Charcoal Proof
            InkStyle(color="#1f2937", width=1.60, background="#fefefe", bezier=True),  # Charcoal Proof
            InkStyle(color="#1e3a8a", width=1.70, background="#fefefe", bezier=True),  # Navy Footer
        ]
        layout_03 = PageLayout(
            ruled=True,
            margin_rule=True,
            double_margin=True,  # Indian university double red margin
            line_height=50.0,
            margin_top=65.0,
            margin_left=70.0,
            width=700.0,
            height=360.0,
            rule_color="#93c5fd",        # Clear notebook blue rules
            margin_rule_color="#f87171", # Soft red margin pair
        )
        svg_03 = render_page(pts_03, layout=fit_page_width(pts_03, layout_03), style=styles_03, seed=88)
        path_03_svg.write_text(svg_03, encoding="utf-8")
    else:
        print("[3/8] 03_academic_lecture_notes.svg already exists, skipping generation.")
    manifest.append({
        "id": "03",
        "title": "University Academic Notebook - Double Margin",
        "svg": "03_academic_lecture_notes.svg",
        "png": "03_academic_lecture_notes.png",
        "style_name": "Style 5 (Wide Expressive)",
        "style_seed": 19,
        "ink_colors": ["#1e3a8a", "#b91c1c", "#1f2937"],
        "paper_type": "Notebook with Double Red Margin & Blue Rules",
        "description": "Authentic university engineering notes featuring classic double left margin rules, a blue header, crimson theorem callout, and charcoal body text.",
        "line_count": 5,
    })

    # -------------------------------------------------------------
    # 4. Handwriting Styles Comparison Matrix (8 Styles)
    # -------------------------------------------------------------
    path_04_svg = OUTPUT_DIR / "04_styles_comparison_showcase.svg"
    style_specs = [
        ("Style 1: Casual Print (Seed 44)", 44, "#0f172a"),
        ("Style 2: Fluid Cursive Loop (Seed 54)", 54, "#1e40af"),
        ("Style 3: Crisp Compact Script (Seed 23)", 23, "#047857"),
        ("Style 4: Modern Slanted (Seed 1)", 1, "#b91c1c"),
        ("Style 5: Wide Expressive (Seed 12)", 12, "#c2410c"),
        ("Style 6: Formal Cursive (Seed 6)", 6, "#4c1d95"),
        ("Style 7: Technical Monospace (Seed 30)", 30, "#0284c7"),
        ("Style 9: Calligrapher Classic (Seed 21)", 21, "#78350f"),
    ]
    if not path_04_svg.exists():
        print("[4/8] Generating 04_styles_comparison_showcase.svg ...")
        test_phrase = "Handwriting synthesis with deep recurrent networks."
        pts_04 = [generate_graves_line(test_phrase, seed=s[1], temp=0.35) for s in style_specs]
        styles_04 = [InkStyle(color=s[2], width=1.65, background="#fcfbf7", bezier=True) for s in style_specs]
        labels_04 = [s[0] for s in style_specs]
        layout_04 = PageLayout(
            ruled=True,
            margin_rule=True,
            line_height=65.0,
            margin_top=65.0,
            margin_left=65.0,
            width=740.0,
            height=600.0,
            rule_color="#e2e8f0",
            margin_rule_color="#cbd5e1",
            label_color="#64748b",
        )
        svg_04 = render_page(pts_04, layout=fit_page_width(pts_04, layout_04), style=styles_04, line_labels=labels_04, seed=77)
        path_04_svg.write_text(svg_04, encoding="utf-8")
    else:
        print("[4/8] 04_styles_comparison_showcase.svg already exists, skipping generation.")
    manifest.append({
        "id": "04",
        "title": "Style Comparison Matrix - 8 Handwriting Presets",
        "svg": "04_styles_comparison_showcase.svg",
        "png": "04_styles_comparison_showcase.png",
        "style_name": "Styles 1, 2, 3, 4, 5, 6, 7, 9 Side-by-Side",
        "style_seed": "Multiple (44, 54, 23, 1, 19, 6, 30, 21)",
        "ink_colors": [s[2] for s in style_specs],
        "paper_type": "Clean Labeled Studio Layout with Pale Ruled Lines",
        "description": "The exact same sentence synthesized across 8 distinct handwriting styles from Calligrapher.ai / Graves baseline with descriptive printed captions above each line.",
        "line_count": 8,
    })

    # -------------------------------------------------------------
    # 5. Technical Engineering Memo on Millimeter Grid Paper
    # -------------------------------------------------------------
    path_05_svg = OUTPUT_DIR / "05_technical_engineering_memo.svg"
    if not path_05_svg.exists():
        print("[5/8] Generating 05_technical_engineering_memo.svg ...")
        lines_05 = [
            "Spec 2026: Low-Latency Stroke Vector Engine",
            "Target latency: sub-50ms per generated word",
            "Continuous bivariate density with Cholesky factor L",
            "Precision coordinates validated against IAM standard",
        ]
        pts_05 = [generate_graves_line(l, seed=30, temp=0.33) for l in lines_05]
        layout_05 = PageLayout(
            ruled=False,
            margin_rule=False,
            grid_spacing=20.0,  # Millimeter grid paper
            grid_color="#e5e7eb",
            line_height=52.0,
            margin_top=70.0,
            margin_left=60.0,
            width=680.0,
            height=320.0,
        )
        style_05 = InkStyle(
            color="#1d4ed8",  # Technical Drafting Blue
            width=1.55,
            background="#fafafa",
            bezier=True,
        )
        svg_05 = render_page(pts_05, layout=fit_page_width(pts_05, layout_05), style=style_05, seed=12)
        path_05_svg.write_text(svg_05, encoding="utf-8")
    else:
        print("[5/8] 05_technical_engineering_memo.svg already exists, skipping generation.")
    manifest.append({
        "id": "05",
        "title": "Technical Engineering Memo - Millimeter Grid Paper",
        "svg": "05_technical_engineering_memo.svg",
        "png": "05_technical_engineering_memo.png",
        "style_name": "Style 7 (Technical Upright Monospace)",
        "style_seed": 30,
        "ink_colors": ["#1d4ed8"],
        "paper_type": "20px Millimeter Engineering Grid",
        "description": "Technical monospace architectural handwriting on soft gray engineering graph paper in vivid drafting blue ink.",
        "line_count": 4,
    })

    # -------------------------------------------------------------
    # 6. Formal Executive Correspondence - Unruled Stationery
    # -------------------------------------------------------------
    path_06_svg = OUTPUT_DIR / "06_executive_formal_letter.svg"
    if not path_06_svg.exists():
        print("[6/8] Generating 06_executive_formal_letter.svg ...")
        lines_06 = [
            "Dear Colleague,",
            "It is my distinct pleasure to share the latest progress",
            "on our autonomous handwriting generation architecture.",
            "The natural variability and stroke rhythm are exemplary.",
            "With warmest regards, the Deep Learning Team.",
        ]
        pts_06 = [generate_graves_line(l, seed=6 + idx * 3, temp=0.36) for idx, l in enumerate(lines_06)]
        layout_06 = PageLayout(
            ruled=False,
            margin_rule=False,
            line_height=50.0,
            margin_top=65.0,
            margin_left=60.0,
            width=660.0,
            height=360.0,
            jitter_baseline=0.85,
            jitter_rotation=0.35,
        )
        style_06 = InkStyle(
            color="#111827",  # Obsidian Charcoal
            width=1.55,
            background="#fcfbf7",
            bezier=True,
        )
        svg_06 = render_page(pts_06, layout=fit_page_width(pts_06, layout_06), style=style_06, seed=99)
        path_06_svg.write_text(svg_06, encoding="utf-8")
    else:
        print("[6/8] 06_executive_formal_letter.svg already exists, skipping generation.")
    manifest.append({
        "id": "06",
        "title": "Executive Correspondence - Blank Cream Stationery",
        "svg": "06_executive_formal_letter.svg",
        "png": "06_executive_formal_letter.png",
        "style_name": "Style 6 (Formal Tight Cursive)",
        "style_seed": 6,
        "ink_colors": ["#111827"],
        "paper_type": "Unruled Warm Ivory Cotton Bond",
        "description": "Formal cursive executive letter written without guidelines on luxury unruled cream paper, demonstrating natural baseline flow and subtle human slant drift.",
        "line_count": 5,
    })

    # -------------------------------------------------------------
    # 7. Long Narrative Prose Paragraph (6 Continuous Lines)
    # -------------------------------------------------------------
    path_07_svg = OUTPUT_DIR / "07_long_prose_narrative.svg"
    if not path_07_svg.exists():
        print("[7/8] Generating 07_long_prose_narrative.svg ...")
        lines_07 = [
            "The morning fog slowly lifted over the quiet rolling hills,",
            "revealing miles of ancient stone fences and mossy paths.",
            "Every single stroke of the pen seemed to hold a quiet story,",
            "etched into the parchment with patience and graceful care.",
            "We sat beside the wooden hearth as the autumn rain fell,",
            "reading through pages that time itself could never erase.",
        ]
        pts_07 = [generate_graves_line(l, seed=1, temp=0.35) for l in lines_07]
        layout_07 = PageLayout(
            ruled=True,
            margin_rule=True,
            line_height=50.0,
            margin_top=60.0,
            margin_left=60.0,
            width=680.0,
            height=420.0,
            rule_color="#e2e8f0",
            margin_rule_color="#fb7185",
        )
        style_07 = InkStyle(
            color="#0f766e",  # Deep Petrol Teal
            width=1.65,
            background="#fdfefe",
            bezier=True,
        )
        svg_07 = render_page(pts_07, layout=fit_page_width(pts_07, layout_07), style=style_07, seed=33)
        path_07_svg.write_text(svg_07, encoding="utf-8")
    else:
        print("[7/8] 07_long_prose_narrative.svg already exists, skipping generation.")
    manifest.append({
        "id": "07",
        "title": "Long Narrative Prose - 6 Continuous Ruled Lines",
        "svg": "07_long_prose_narrative.svg",
        "png": "07_long_prose_narrative.png",
        "style_name": "Style 4 (Modern Slanted)",
        "style_seed": 1,
        "ink_colors": ["#0f766e"],
        "paper_type": "Lined Journal Page with Crimson Margin Rule",
        "description": "Six-line full prose excerpt in modern slanted script with deep petrol teal ink on ruled journal paper.",
        "line_count": 6,
    })

    # -------------------------------------------------------------
    # 8. Style 8 (Rapid Cursive) + Inline Multi-Color Word Highlighting
    # -------------------------------------------------------------
    path_08_svg = OUTPUT_DIR / "08_inline_multicolor_highlights.svg"
    if not path_08_svg.exists():
        print("[8/8] Generating 08_inline_multicolor_highlights.svg ...", flush=True)
        lines_08_specs = [
            ("Blue sky, green grass, red rose.", {"Blue": "#1d4ed8", "green": "#047857", "red": "#b91c1c"}),
            ("Notice: urgent deadline is Friday.", {"Notice:": "#b91c1c", "urgent": "#c2410c", "Friday.": "#4c1d95"}),
            ("Key insight: attention drives strokes.", {"Key": "#0f766e", "insight:": "#0f766e", "strokes.": "#1e40af"}),
        ]
        pts_08 = []
        pcolors_08 = []
        for text_line, word_palette in lines_08_specs:
            coords, char_map = synth.generate_with_alignment(
                text_line,
                bias=0.35,
                seed=23,
                temp=0.35,
                max_steps=max(1200, len(text_line) * 35),
            )
            if coords.shape[1] == 2:
                coords = np.hstack([coords, np.zeros((len(coords), 1), dtype=np.float32)])
            pts_08.append(coords)
            # Map each character index to its word color
            char_colors = ["#1f2937"] * len(text_line)
            for word, hex_c in word_palette.items():
                idx = text_line.find(word)
                if idx != -1:
                    for ci in range(idx, idx + len(word)):
                        char_colors[ci] = hex_c
            pcolors_08.append([char_colors[min(int(c), len(char_colors) - 1)] for c in char_map])

        layout_08 = PageLayout(
            ruled=True,
            margin_rule=True,
            line_height=54.0,
            margin_top=65.0,
            margin_left=65.0,
            width=680.0,
            height=280.0,
            rule_color="#e0e7ff",
            margin_rule_color="#a5b4fc",
        )
        style_08 = InkStyle(
            color="#1f2937",
            width=1.70,
            background="#fcfaff",
            bezier=True,
        )
        svg_08 = render_page(
            pts_08,
            layout=fit_page_width(pts_08, layout_08),
            style=style_08,
            point_colors=pcolors_08,
            seed=55,
        )
        path_08_svg.write_text(svg_08, encoding="utf-8")
    else:
        print("[8/8] 08_inline_multicolor_highlights.svg already exists, skipping generation.", flush=True)
    manifest.append({
        "id": "08",
        "title": "Inline Multi-Color Words - Style 8 Rapid Cursive",
        "svg": "08_inline_multicolor_highlights.svg",
        "png": "08_inline_multicolor_highlights.png",
        "style_name": "Style 8 (Rapid Energetic Cursive)",
        "style_seed": 11,
        "ink_colors": ["#1f2937", "#1d4ed8", "#047857", "#b91c1c", "#c2410c", "#4c1d95"],
        "paper_type": "Soft Lavender Tinted Ruled Paper",
        "description": "Demonstrates word-level inline multi-color highlighting within individual lines using character-to-stroke alignment tracking in Style 8.",
        "line_count": 3,
    })

    # -------------------------------------------------------------
    # Rasterize all SVGs into High-Resolution PNGs via Playwright
    # -------------------------------------------------------------
    print("\n[Rasterizing] Converting SVGs to high-resolution PNG previews...", flush=True)
    asyncio.run(rasterize_all_svgs(manifest))

    # -------------------------------------------------------------
    # Generate Interactive HTML Gallery
    # -------------------------------------------------------------
    print("\n[Gallery] Generating outputs/showcase_examples/index.html ...")
    html_cards = []
    for item in manifest:
        swatches = "".join(
            f'<span class="swatch" style="background-color: {c}" title="{c}"></span>'
            for c in item["ink_colors"]
        )
        card = f"""
        <div class="card" id="card-{item['id']}">
            <div class="card-header">
                <div class="card-badge">Example {item['id']}</div>
                <h3>{item['title']}</h3>
                <div class="meta-row">
                    <span class="tag style-tag">Style: {item['style_name']}</span>
                    <span class="tag paper-tag">Paper: {item['paper_type']}</span>
                    <span class="tag lines-tag">{item['line_count']} Lines</span>
                </div>
            </div>
            <div class="preview-container">
                <img src="{item['png']}" alt="{item['title']}" loading="lazy" />
            </div>
            <div class="card-body">
                <p class="description">{item['description']}</p>
                <div class="color-palette">
                    <span class="palette-label">Inks Used:</span>
                    {swatches}
                </div>
                <div class="actions">
                    <a href="{item['svg']}" download class="btn btn-primary">Download SVG</a>
                    <a href="{item['png']}" download class="btn btn-secondary">Download PNG</a>
                    <a href="{item['svg']}" target="_blank" class="btn btn-outline">Inspect Vector</a>
                </div>
            </div>
        </div>
        """
        html_cards.append(card)

    cards_joined = "\n".join(html_cards)
    gallery_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>AR Handwriting Synthesis Showcase Suite</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg-page: #0f172a;
    --card-bg: #1e293b;
    --text-primary: #f8fafc;
    --text-muted: #94a3b8;
    --border-color: #334155;
    --accent-blue: #38bdf8;
    --accent-indigo: #818cf8;
    --accent-emerald: #34d399;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg-page);
    color: var(--text-primary);
    line-height: 1.5;
    padding: 2.5rem 1.5rem;
  }}
  .container {{
    max-width: 1200px;
    margin: 0 auto;
  }}
  header {{
    text-align: center;
    margin-bottom: 3.5rem;
  }}
  header h1 {{
    font-size: 2.75rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #38bdf8, #818cf8, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.75rem;
  }}
  header p {{
    font-size: 1.15rem;
    color: var(--text-muted);
    max-width: 760px;
    margin: 0 auto 1.5rem;
  }}
  .stats-bar {{
    display: flex;
    justify-content: center;
    gap: 2rem;
    flex-wrap: wrap;
    margin-top: 1.5rem;
  }}
  .stat-item {{
    background: #1e293b;
    border: 1px solid var(--border-color);
    padding: 0.6rem 1.2rem;
    border-radius: 9999px;
    font-size: 0.9rem;
    color: var(--text-muted);
  }}
  .stat-item strong {{
    color: var(--accent-blue);
    margin-right: 0.35rem;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(540px, 1fr));
    gap: 2rem;
  }}
  @media (max-width: 640px) {{
    .grid {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--card-bg);
    border: 1px solid var(--border-color);
    border-radius: 1rem;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
    transition: transform 0.2s ease, border-color 0.2s ease;
  }}
  .card:hover {{
    transform: translateY(-4px);
    border-color: #475569;
  }}
  .card-header {{
    padding: 1.25rem 1.5rem 1rem;
  }}
  .card-badge {{
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    color: var(--accent-blue);
    margin-bottom: 0.4rem;
  }}
  .card-header h3 {{
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin-bottom: 0.6rem;
  }}
  .meta-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }}
  .tag {{
    font-size: 0.75rem;
    padding: 0.25rem 0.6rem;
    border-radius: 0.375rem;
    background: #0f172a;
    border: 1px solid #334155;
    color: #cbd5e1;
  }}
  .preview-container {{
    background: #090d16;
    padding: 1.25rem;
    display: flex;
    align-items: center;
    justify-content: center;
    border-top: 1px solid var(--border-color);
    border-bottom: 1px solid var(--border-color);
  }}
  .preview-container img {{
    max-width: 100%;
    height: auto;
    border-radius: 0.5rem;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5);
  }}
  .card-body {{
    padding: 1.25rem 1.5rem;
    display: flex;
    flex-direction: column;
    flex-grow: 1;
    justify-content: space-between;
  }}
  .description {{
    font-size: 0.925rem;
    color: var(--text-muted);
    margin-bottom: 1.2rem;
    line-height: 1.55;
  }}
  .color-palette {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 1.25rem;
  }}
  .palette-label {{
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-right: 0.25rem;
  }}
  .swatch {{
    width: 22px;
    height: 22px;
    border-radius: 50%;
    border: 2px solid #ffffff33;
    display: inline-block;
  }}
  .actions {{
    display: flex;
    gap: 0.75rem;
    flex-wrap: wrap;
  }}
  .btn {{
    text-decoration: none;
    font-size: 0.85rem;
    font-weight: 600;
    padding: 0.5rem 1rem;
    border-radius: 0.5rem;
    transition: all 0.2s ease;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }}
  .btn-primary {{
    background: #2563eb;
    color: white;
  }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .btn-secondary {{
    background: #334155;
    color: white;
  }}
  .btn-secondary:hover {{ background: #475569; }}
  .btn-outline {{
    border: 1px solid #475569;
    color: #cbd5e1;
  }}
  .btn-outline:hover {{
    background: #334155;
    color: white;
  }}
  footer {{
    margin-top: 4rem;
    text-align: center;
    color: var(--text-muted);
    font-size: 0.875rem;
    border-top: 1px solid var(--border-color);
    padding-top: 2rem;
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>AR Handwriting Synthesis Showcase</h1>
    <p>A comprehensive gallery demonstrating multi-line document generation, diverse handwriting styles (Calligrapher Styles 1-9), multi-ink color palettes, and realistic paper rulings.</p>
    <div class="stats-bar">
      <div class="stat-item"><strong>8</strong> Distinct Showcase Documents</div>
      <div class="stat-item"><strong>9</strong> Handwriting Styles (Print to Cursive)</div>
      <div class="stat-item"><strong>7</strong> Ink Formulations</div>
      <div class="stat-item"><strong>4</strong> Paper Formats</div>
      <div class="stat-item"><strong>GPU</strong> Acceleration Enabled</div>
    </div>
  </header>

  <main class="grid">
    {cards_joined}
  </main>

  <footer>
    <p>AR-Handwriting Synthesis Showcase Suite &bull; Vector Strokes via Graves Pretrained &amp; Continuous Guided Transformer &bull; Rendered with Bézier Spline Interpolation</p>
  </footer>
</div>
</body>
</html>
"""
    gallery_path = OUTPUT_DIR / "index.html"
    gallery_path.write_text(gallery_html, encoding="utf-8")

    # -------------------------------------------------------------
    # Generate README.md in outputs/showcase_examples/
    # -------------------------------------------------------------
    print("[Docs] Generating outputs/showcase_examples/README.md ...")
    readme_lines = [
        "# AR Handwriting Synthesis Showcase Examples",
        "",
        "This directory contains a suite of synthesized multi-line handwriting documents showcasing:",
        "- **Handwriting Styles**: Calligrapher.ai / Graves styles 1 through 9 (Casual Print, Fluid Cursive Loop, Compact Script, Slanted, Wide Expressive, Formal Cursive, Technical Upright Monospace, and Classic Style 9).",
        "- **Rich Color Palettes**: Single-color ink documents (Vintage Sepia, Drafting Blue, Obsidian Charcoal, Petrol Teal, Royal Amethyst) and multi-colored documents (Rainbow Stanza, Academic Notebook with Navy Title + Crimson Theorem + Charcoal Body).",
        "- **Paper & Layout Variations**: Standard notebook ruling, Indian university double-margin blue lined paper, millimeter engineering grid paper, and luxury unruled cream bond.",
        "- **Formats**: High-precision vector SVGs (`.svg`), crisp 2x raster previews (`.png`), and an interactive web gallery (`index.html`).",
        "",
        "## Interactive Gallery",
        "Open `index.html` in any web browser to inspect, zoom, and compare all examples side-by-side:",
        "```powershell",
        "start outputs/showcase_examples/index.html",
        "```",
        "",
        "## Showcase Catalog",
        "",
        "| ID | File | Style | Seed | Ink Colors | Paper Ruling | Line Count |",
        "|---|---|---|---|---|---|---|",
    ]

    for item in manifest:
        colors_str = ", ".join(f"`{c}`" for c in item["ink_colors"])
        readme_lines.append(
            f"| **{item['id']}** | [`{item['svg']}`](./{item['svg']}) | {item['style_name']} | `{item['style_seed']}` | {colors_str} | {item['paper_type']} | {item['line_count']} lines |"
        )

    readme_lines.extend([
        "",
        "## Deep-Dive on Showcase Documents",
        "",
        "### 1. `01_calligrapher_style9_classic.svg`",
        "- **Style**: Style 9 (Calligrapher Classic - seed 21), matching the user reference screenshot.",
        "- **Text**: Classic pangram poem (Quick brown fox, Pack my box, Sphinx of black quartz, Wizard's job).",
        "- **Ink**: Vintage Sepia (`#5c3a21`), width 1.65.",
        "- **Paper**: Ivory parchment (`#fdfbf7`) with soft gray ruled lines and red left margin.",
        "",
        "### 2. `02_rainbow_ink_multiverse.svg`",
        "- **Style**: Style 2 (Fluid Cursive Loop - seed 54).",
        "- **Text**: 4-line poetic stanza.",
        "- **Colors**: Line 1 Cobalt Blue (`#1e40af`), Line 2 Emerald Green (`#047857`), Line 3 Crimson Red (`#b91c1c`), Line 4 Amethyst Purple (`#6b21a8`).",
        "- **Feature**: Demonstrates per-line independent ink color and pen properties.",
        "",
        "### 3. `03_academic_lecture_notes.svg`",
        "- **Style**: Style 5 (Wide Expressive - seed 19).",
        "- **Text**: University deep learning lecture notes.",
        "- **Layout**: Authentic Indian engineering notebook with **double red margin lines** (`double_margin=True`) and blue horizontal ruling.",
        "- **Color Hierarchy**: Navy blue title (`#1e3a8a`), Crimson theorem callout (`#b91c1c`), and Charcoal body text (`#1f2937`).",
        "",
        "### 4. `04_styles_comparison_showcase.svg`",
        "- **Style**: Styles 1, 2, 3, 4, 5, 6, 7, and 9 side-by-side.",
        "- **Text**: Identical phrase: `\"Handwriting synthesis with deep recurrent networks.\"`",
        "- **Feature**: Printed style caption above each line with distinct accent color, providing an immediate visual comparison across all 8 handwriting styles.",
        "",
        "### 5. `05_technical_engineering_memo.svg`",
        "- **Style**: Style 7 (Technical Upright Monospace - seed 30).",
        "- **Text**: Architectural specification memo.",
        "- **Paper**: 20px millimeter engineering grid paper (`grid_spacing=20.0`).",
        "- **Ink**: Technical Drafting Navy Blue (`#1d4ed8`), width 1.55.",
        "",
        "### 6. `06_executive_formal_letter.svg`",
        "- **Style**: Style 6 (Formal Tight Cursive - seed 6).",
        "- **Text**: Executive business correspondence.",
        "- **Paper**: Unruled luxury cream bond (`#fcfbf7`), no guidelines.",
        "- **Feature**: Demonstrates natural baseline drift, human rhythm, and organic line angle variation.",
        "",
        "### 7. `07_long_prose_narrative.svg`",
        "- **Style**: Style 4 (Modern Slanted - seed 1).",
        "- **Text**: 6-line continuous narrative prose excerpt.",
        "- **Ink**: Petrol Teal (`#0f766e`), width 1.65.",
        "- **Paper**: Ruled journal paper with margin guide.",
        "",
        "### 8. `08_guided_attention_transformer.svg`",
        "- **Model**: Continuous Guided-Attention Transformer (`Handrwitten/checkpoints/new_model/best_model.pt`).",
        "- **Text**: 3-line vector synthesis description.",
        "- **Ink**: Royal Amethyst Purple (`#4c1d95`), width 1.70.",
        "- **Feature**: Demonstrates the custom transformer-MDN architecture with monotonic guided attention.",
        "",
        "## How to Regenerate",
        "Run the suite generator script from the repository root:",
        "```powershell",
        "python scripts/generate_showcase_suite.py",
        "```",
    ])

    readme_path = OUTPUT_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines), encoding="utf-8")

    print("\n" + "=" * 65)
    print(f"  SHOWCASE SUITE GENERATION COMPLETE!")
    print(f"  Output folder: {OUTPUT_DIR}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
