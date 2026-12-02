"""Multi-Feature Multiline Handwriting Showcase Generator.

Creates the top-level ``showcase/`` directory containing SVG + PNG specimens
and an interactive HTML gallery demonstrating:
  1. Distinct handwriting styles (IAM writer priming + style/bias tuning)
  2. Multi-color inks (per-line hierarchy + attention-aligned inline word highlights)
  3. Multiline notebook essays with Indian school double-margin ruling
  4. Legibility bias & pen-nib thickness / speed-pressure modulation spectrum
  5. Vintage parchment literary poetry
  6. Engineering blueprint grid with stress-proof symbol & repetition robustness
  7. Dark slate chalkboard mode with luminous neon/gold inks
  8. Color-coded academic study guide combining all capabilities
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
HWS_DIR = REPO_ROOT / "Handrwitten"
if str(HWS_DIR) not in sys.path:
    sys.path.insert(0, str(HWS_DIR))

from hws.iam import parse_stroke_xml
from hws.pretrained_model import PretrainedGravesSynthesis, sanitize_and_normalize
from hws.render import InkStyle, PageLayout, render_page
from playwright.async_api import async_playwright


SHOWCASE_DIR = REPO_ROOT / "showcase"
IAM_STROKES_ROOT = HWS_DIR / "datas" / "raw" / "iam-ondb" / "lineStrokes"


@dataclass
class LineSpec:
    """Configuration for synthesizing and styling a single line inside a page."""

    text: str
    color: str = "#16213e"
    width: float = 1.65
    variable_width: bool = False
    width_contrast: float = 0.45
    bias: float = 0.85
    temp: float = 0.35
    seed: int = 21
    label: str | None = None
    prime_rel_xml: str | None = None
    prime_text: str | None = None
    inline_colors: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class PageSpec:
    """Configuration for a multi-line showcase document."""

    slug: str
    title: str
    subtitle: str
    badges: list[str]
    lines: list[LineSpec]
    background: str = "#fdfdf8"
    width: float = 650.0
    line_height: float = 52.0
    margin_left: float = 68.0
    margin_top: float = 70.0
    margin_right: float = 42.0
    ruled: bool = True
    rule_color: str = "#c9d6e3"
    margin_rule: bool = False
    double_margin: bool = False
    margin_rule_color: str = "#e8a0a0"
    grid_spacing: float = 0.0
    grid_color: str = "#dbe4f0"
    label_color: str = "#64748b"


def build_point_colors(
    clean_text: str,
    char_indices: np.ndarray,
    spans: list[tuple[str, str]],
    default_color: str,
) -> list[str]:
    """Map substring color spans onto per-point attention-aligned color strings."""
    palette = [default_color] * max(1, len(clean_text))
    for substr, hex_color in spans:
        start = clean_text.find(substr)
        if start != -1:
            end = min(len(palette), start + len(substr))
            for idx in range(start, end):
                palette[idx] = hex_color
    return [
        palette[int(c)] if 0 <= int(c) < len(palette) else default_color
        for c in char_indices
    ]


def build_showcase_specs() -> list[PageSpec]:
    """Define the 8 curated showcase documents covering styles, colors, and layouts."""
    sample_sentence = "The quick brown fox jumps"

    return [
        PageSpec(
            slug="01_handwriting_styles_specimen",
            title="Handwriting Styles Specimen Sheet",
            subtitle="Six distinct handwriting personalities primed from real IAM writers plus calibrated bias & temperature controls.",
            badges=["6 Writer Styles", "IAM Priming", "Multiline", "Color-Coded"],
            background="#fdfdf8",
            width=660.0,
            line_height=62.0,
            margin_top=76.0,
            ruled=True,
            margin_rule=True,
            lines=[
                LineSpec(
                    text=sample_sentence,
                    color="#111827",
                    width=1.65,
                    bias=1.10,
                    temp=0.30,
                    seed=7,
                    label="Style 1 · Classic Neat Print (Writer b04-229z · Bias 1.10)",
                    prime_rel_xml="b04/b04-229/b04-229z-06.xml",
                    prime_text="is five years old.",
                ),
                LineSpec(
                    text=sample_sentence,
                    color="#1e3a8a",
                    width=1.65,
                    bias=0.65,
                    temp=0.38,
                    seed=12,
                    label="Style 2 · Executive Slanted Cursive (Writer a02-000 · Bias 0.65)",
                    prime_rel_xml="a02/a02-000/a02-000-01.xml",
                    prime_text="MR . Macmillan has",
                ),
                LineSpec(
                    text=sample_sentence,
                    color="#065f46",
                    width=1.60,
                    bias=0.95,
                    temp=0.32,
                    seed=5,
                    label="Style 3 · Compact Academic Script (Writer a04-246z · Bias 0.95)",
                    prime_rel_xml="a04/a04-246/a04-246z-06.xml",
                    prime_text="in a more remote area.",
                ),
                LineSpec(
                    text=sample_sentence,
                    color="#5c2c16",
                    width=1.70,
                    bias=0.50,
                    temp=0.42,
                    seed=9,
                    label="Style 4 · Expressive Angular Cursive (Writer a03-017 · Bias 0.50)",
                    prime_rel_xml="a03/a03-017/a03-017-01.xml",
                    prime_text="Prince Souvanna Phouma",
                ),
                LineSpec(
                    text=sample_sentence,
                    color="#581c87",
                    width=1.70,
                    bias=0.80,
                    temp=0.35,
                    seed=3,
                    label="Style 5 · Rounded Calligraphic Flow (Writer a10-673z · Bias 0.80)",
                    prime_rel_xml="a10/a10-673/a10-673z-07.xml",
                    prime_text='be "a little soft.',
                ),
                LineSpec(
                    text=sample_sentence,
                    color="#881337",
                    width=1.75,
                    bias=1.20,
                    temp=0.28,
                    seed=11,
                    label="Style 6 · Formal High-Ascender Print (Writer a05-297z · Bias 1.20)",
                    prime_rel_xml="a05/a05-297/a05-297z-01.xml",
                    prime_text="Now that the Berlin",
                ),
            ],
        ),
        PageSpec(
            slug="02_multicolor_inline_showcase",
            title="Multi-Color Inks & Inline Word Highlighting",
            subtitle="Attention-aligned stroke coloring switches pen pigments seamlessly inside the exact same cursive line without breaking spacing or baselines.",
            badges=["Inline Multi-Color", "9 Ink Pigments", "Unbroken Cursive"],
            background="#ffffff",
            width=650.0,
            line_height=54.0,
            margin_top=70.0,
            ruled=True,
            margin_rule=False,
            lines=[
                LineSpec(text="Color & Highlight Showcase", color="#b91c1c", width=2.05, bias=1.0, seed=21),
                LineSpec(text="Multi-ink stroke composition", color="#1d4ed8", width=1.80, bias=0.90, seed=44),
                LineSpec(
                    text="Write in Blue or Red ink,",
                    color="#1f2937",
                    width=1.85,
                    bias=0.90,
                    seed=19,
                    inline_colors=[("Blue", "#1d4ed8"), ("Red", "#dc2626")],
                ),
                LineSpec(
                    text="mark in Green or Violet",
                    color="#1f2937",
                    width=1.85,
                    bias=0.90,
                    seed=6,
                    inline_colors=[("Green", "#059669"), ("Violet", "#7c3aed")],
                ),
                LineSpec(
                    text="with Warm Amber and Teal",
                    color="#1f2937",
                    width=1.85,
                    bias=0.90,
                    seed=30,
                    inline_colors=[("Amber", "#d97706"), ("Teal", "#0d9488")],
                ),
                LineSpec(
                    text="all on one smooth line!",
                    color="#1f2937",
                    width=1.85,
                    bias=0.90,
                    seed=11,
                    inline_colors=[("one", "#1e3a8a"), ("smooth", "#be185d"), ("line!", "#047857")],
                ),
            ],
        ),
        PageSpec(
            slug="03_multiline_indian_notebook",
            title="Multiline Paragraph on Indian Ruled Notebook",
            subtitle="Full 9-line handwritten composition with double red vertical margins, realistic horizontal baseline jitter, and Fountain Navy ink.",
            badges=["9-Line Essay", "Double Margin Rule", "Fountain Blue Ink"],
            background="#fdfcf7",
            width=640.0,
            line_height=48.0,
            margin_left=74.0,
            margin_top=68.0,
            ruled=True,
            margin_rule=True,
            double_margin=True,
            lines=[
                LineSpec(text="Handwriting Synthesis Notes", color="#0f3460", width=1.85, bias=1.00, seed=21),
                LineSpec(text="Vector strokes preserve the", color="#16213e", width=1.60, bias=0.82, seed=28),
                LineSpec(text="fluid cadence of a real pen", color="#16213e", width=1.60, bias=0.82, seed=35),
                LineSpec(text="moving cleanly across paper.", color="#16213e", width=1.60, bias=0.82, seed=42),
                LineSpec(text="Unlike static raster fonts,", color="#16213e", width=1.60, bias=0.82, seed=49),
                LineSpec(text="every letter adapts subtly", color="#16213e", width=1.60, bias=0.82, seed=56),
                LineSpec(text="in spacing, curve, and slant", color="#16213e", width=1.60, bias=0.82, seed=63),
                LineSpec(text="while staying on the line.", color="#16213e", width=1.60, bias=0.82, seed=70),
                LineSpec(text="Capstone Project - GLA 2026", color="#1d4ed8", width=1.70, bias=0.95, seed=77),
            ],
        ),
        PageSpec(
            slug="04_legibility_and_nib_spectrum",
            title="Legibility Bias, Nib Width & Pen Pressure",
            subtitle="Demonstrates continuous control over sampling temperature/bias and velocity-modulated calligraphic stroke thickness.",
            badges=["Bias 0.25 -> 1.60", "Nib 0.90 -> 2.45", "Pressure Contrast"],
            background="#fdfdf8",
            width=660.0,
            line_height=62.0,
            margin_top=76.0,
            ruled=True,
            margin_rule=True,
            lines=[
                LineSpec(
                    text="Smooth cursive stroke flow",
                    color="#334155",
                    width=1.60,
                    bias=0.25,
                    temp=0.45,
                    seed=19,
                    label="Legibility 0.25 (Wild Expressive Cursive · Temp 0.45)",
                ),
                LineSpec(
                    text="Smooth cursive stroke flow",
                    color="#1e3a8a",
                    width=1.60,
                    bias=0.75,
                    temp=0.35,
                    seed=19,
                    label="Legibility 0.75 (Balanced Natural Script · Temp 0.35)",
                ),
                LineSpec(
                    text="Smooth cursive stroke flow",
                    color="#065f46",
                    width=1.60,
                    bias=1.60,
                    temp=0.25,
                    seed=19,
                    label="Legibility 1.60 (Ultra-Neat Calligraphic Print · Temp 0.25)",
                ),
                LineSpec(
                    text="Fine 0.90mm Technical Pen",
                    color="#1f2937",
                    width=0.90,
                    bias=0.95,
                    temp=0.32,
                    seed=6,
                    label="Stroke Width 0.90px (Fine Micro-Liner Nib)",
                ),
                LineSpec(
                    text="Bold 2.45mm Marker Stroke",
                    color="#7c2d12",
                    width=2.45,
                    bias=0.95,
                    temp=0.32,
                    seed=30,
                    label="Stroke Width 2.45px (Broad Felt-Tip Marker Nib)",
                ),
                LineSpec(
                    text="Pressure Variable Calligraphic Ink",
                    color="#111827",
                    width=2.35,
                    variable_width=True,
                    width_contrast=0.52,
                    bias=0.95,
                    temp=0.32,
                    seed=21,
                    label="Variable Velocity Contrast (Slow downstrokes thick, fast upstrokes thin)",
                ),
            ],
        ),
        PageSpec(
            slug="05_vintage_parchment_poetry",
            title="Literary Verse on Warm Vintage Parchment",
            subtitle="Unruled antique cream stationery paired with warm Walnut Sepia fountain ink and organic rhythmic indentation.",
            badges=["Vintage Parchment", "Sepia Walnut Ink", "7-Line Poetry"],
            background="#f5ebd6",
            width=620.0,
            line_height=50.0,
            margin_left=72.0,
            margin_top=74.0,
            ruled=False,
            margin_rule=False,
            lines=[
                LineSpec(text="Two roads diverged in a", color="#451a03", width=1.70, bias=0.80, seed=54),
                LineSpec(text="yellow wood, and sorry I", color="#451a03", width=1.70, bias=0.80, seed=61),
                LineSpec(text="could not travel both", color="#451a03", width=1.70, bias=0.80, seed=68),
                LineSpec(text="And be one traveler, long", color="#451a03", width=1.70, bias=0.80, seed=75),
                LineSpec(text="I stood and looked down", color="#451a03", width=1.70, bias=0.80, seed=82),
                LineSpec(text="one as far as I could.", color="#451a03", width=1.70, bias=0.80, seed=89),
                LineSpec(text="- Robert Frost", color="#78350f", width=1.85, bias=0.95, seed=21),
            ],
        ),
        PageSpec(
            slug="06_engineering_grid_technical",
            title="Engineering Blueprint Grid & Stress Robustness",
            subtitle="Proves our Dwell Governor and Hybrid Motor Primitives handle dates, ratios, repeated 'H', and slashes cleanly on graph paper.",
            badges=["Graph Grid Paper", "Dwell Governor", "Zero Barcode Loops"],
            background="#f8fafc",
            width=650.0,
            line_height=54.0,
            margin_left=64.0,
            margin_top=70.0,
            ruled=False,
            margin_rule=False,
            grid_spacing=18.0,
            grid_color="#dbe4f0",
            lines=[
                LineSpec(text="Lab Log - Nov 25, 2026", color="#0369a1", width=1.80, bias=1.0, seed=21),
                LineSpec(text="Batch ID: HWS - 2026 / v2", color="#0f172a", width=1.65, bias=0.90, seed=44),
                LineSpec(text="Attractor test: HHHHHHHH", color="#0f172a", width=1.65, bias=0.85, seed=42),
                LineSpec(text="//////", color="#0369a1", width=1.90, bias=0.85, seed=42),
                LineSpec(text="Status: 100% Stable Pass", color="#047857", width=1.75, bias=0.95, seed=11),
                LineSpec(text="Tests: 78 / 78 Verified", color="#0f172a", width=1.65, bias=0.95, seed=6),
            ],
        ),
        PageSpec(
            slug="07_chalkboard_dark_mode",
            title="Dark Studio & Chalkboard Luminance Mode",
            subtitle="Reverse-polarity dark charcoal canvas showing glowing Cyan, Gold, Mint, White, and Violet vector handwriting paths.",
            badges=["Dark Slate Canvas", "Chalk & Neon Inks", "Multiline"],
            background="#0f172a",
            width=640.0,
            line_height=54.0,
            margin_left=66.0,
            margin_top=70.0,
            ruled=True,
            rule_color="#1e293b",
            margin_rule=True,
            margin_rule_color="#475569",
            lines=[
                LineSpec(text="Midnight Studio Ink Mode", color="#38bdf8", width=1.85, bias=0.95, seed=21),
                LineSpec(text="Warm Golden Highlighting", color="#fbbf24", width=1.75, bias=0.85, seed=44),
                LineSpec(text="Crisp Emerald Annotation", color="#34d399", width=1.75, bias=0.85, seed=54),
                LineSpec(text="Clean White Chalk Flow", color="#f1f5f9", width=1.75, bias=0.90, seed=23),
                LineSpec(text="Scalable Vector Precision", color="#c084fc", width=1.75, bias=0.90, seed=1),
            ],
        ),
        PageSpec(
            slug="08_structured_study_notes",
            title="Color-Coded University Study Guide",
            subtitle="Combines Indian ruled margins, crimson headers, royal blue subheadings, inline highlighted keywords, and multi-line notes on one page.",
            badges=["Full Page Use Case", "Inline Highlights", "Double Margin"],
            background="#fdfdf8",
            width=660.0,
            line_height=50.0,
            margin_left=74.0,
            margin_top=70.0,
            ruled=True,
            margin_rule=True,
            double_margin=True,
            lines=[
                LineSpec(text="Unit 4: Sequence Modeling", color="#991b1b", width=1.95, bias=1.05, seed=21),
                LineSpec(text="Topic: Handwriting Synthesis", color="#1d4ed8", width=1.80, bias=0.95, seed=44),
                LineSpec(
                    text="Key: soft attention",
                    color="#1e293b",
                    width=1.65,
                    bias=0.88,
                    seed=6,
                    inline_colors=[("soft attention", "#047857")],
                ),
                LineSpec(text="tracks character alignment", color="#1e293b", width=1.65, bias=0.88, seed=19),
                LineSpec(
                    text="while Mixture Density heads",
                    color="#1e293b",
                    width=1.65,
                    bias=0.88,
                    seed=30,
                    inline_colors=[("Mixture Density", "#1d4ed8")],
                ),
                LineSpec(text="predict continuous pen", color="#1e293b", width=1.65, bias=0.88, seed=11),
                LineSpec(text="deltas across long lines.", color="#1e293b", width=1.65, bias=0.88, seed=54),
                LineSpec(
                    text="Tip: keep lines concise!",
                    color="#1e293b",
                    width=1.70,
                    bias=0.95,
                    seed=1,
                    inline_colors=[("Tip:", "#b91c1c")],
                ),
            ],
        ),
    ]


def synthesize_pages(synth: PretrainedGravesSynthesis, specs: list[PageSpec]) -> list[dict[str, Any]]:
    """Synthesize all pages, emit SVG files, and collect metadata for gallery/PNG rendering."""
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    metadata: list[dict[str, Any]] = []
    t_all = time.time()

    for page_idx, spec in enumerate(specs, start=1):
        t0 = time.time()
        print(f"\n[{page_idx}/{len(specs)}] Generating '{spec.title}' -> showcase/{spec.slug} ...", flush=True)

        coords_list: list[np.ndarray] = []
        styles_list: list[InkStyle] = []
        pcolors_list: list[list[str] | None] = []
        labels_list: list[str | None] = []
        total_pts = 0

        for line_idx, ls in enumerate(spec.lines):
            prime_pts = None
            prime_text = None
            if ls.prime_rel_xml and ls.prime_text:
                xml_path = IAM_STROKES_ROOT / ls.prime_rel_xml
                if xml_path.is_file():
                    prime_pts = parse_stroke_xml(xml_path)
                    prime_text = ls.prime_text

            clean_t = sanitize_and_normalize(ls.text) if not ls.text.strip().startswith("/") else ls.text.strip()
            coords, char_map = synth.generate_with_alignment(
                text=ls.text,
                bias=ls.bias,
                temp=ls.temp,
                seed=ls.seed,
                prime_text=prime_text,
                prime_points=prime_pts,
            )

            coords_list.append(coords)
            styles_list.append(
                InkStyle(
                    color=ls.color,
                    width=ls.width,
                    variable_width=ls.variable_width,
                    width_contrast=ls.width_contrast,
                    background=spec.background,
                    bezier=True,
                )
            )
            labels_list.append(ls.label)

            if ls.inline_colors and len(coords) > 0:
                pcolors_list.append(build_point_colors(clean_t, char_map, ls.inline_colors, ls.color))
            else:
                pcolors_list.append(None)

            total_pts += len(coords)
            span_h = (coords[:, 1].max() - coords[:, 1].min()) if len(coords) > 0 else 0.0
            print(f"    Line {line_idx + 1}: {ls.text!r:34s} -> {len(coords):3d} pts, h={span_h:4.1f}", flush=True)

        page_h = max(240.0, spec.margin_top + (len(spec.lines) - 1) * spec.line_height + 65.0)
        layout = PageLayout(
            width=spec.width,
            height=page_h,
            margin_left=spec.margin_left,
            margin_top=spec.margin_top,
            margin_right=spec.margin_right,
            line_height=spec.line_height,
            ruled=spec.ruled,
            rule_color=spec.rule_color,
            margin_rule=spec.margin_rule,
            double_margin=spec.double_margin,
            margin_rule_color=spec.margin_rule_color,
            grid_spacing=spec.grid_spacing,
            grid_color=spec.grid_color,
            label_color=spec.label_color,
        )

        svg_str = render_page(
            coords_list,
            layout=layout,
            style=styles_list,
            seed=42,
            point_colors=pcolors_list,
            line_labels=labels_list,
        )
        svg_path = SHOWCASE_DIR / f"{spec.slug}.svg"
        svg_path.write_text(svg_str, encoding="utf-8")
        dt = time.time() - t0
        print(f"  -> Wrote {svg_path.name} ({len(svg_str)/1024:.1f} KB, {total_pts} pts) in {dt:.1f}s", flush=True)

        colors_used = sorted(
            {ls.color for ls in spec.lines}
            | {c for ls in spec.lines for _, c in ls.inline_colors}
        )
        metadata.append({
            "slug": spec.slug,
            "title": spec.title,
            "subtitle": spec.subtitle,
            "badges": spec.badges,
            "svg_file": f"{spec.slug}.svg",
            "png_file": f"{spec.slug}.png",
            "width": int(spec.width),
            "height": int(round(page_h)),
            "num_lines": len(spec.lines),
            "total_points": total_pts,
            "colors": colors_used,
            "background": spec.background,
            "prompt_lines": [ls.text for ls in spec.lines],
        })

    print(f"\nAll {len(specs)} SVG documents synthesized in {time.time() - t_all:.1f}s!", flush=True)
    return metadata


def write_gallery_and_readme(metadata: list[dict[str, Any]]) -> None:
    """Create showcase/index.html and showcase/README.md dynamically from metadata."""
    # 1. HTML Interactive Gallery
    cards_html = []
    for idx, item in enumerate(metadata, start=1):
        badges_html = "".join(f'<span class="badge">{b}</span>' for b in item["badges"])
        swatches_html = "".join(
            f'<span class="swatch" style="background:{c}" title="{c}"></span>' for c in item["colors"]
        )
        prompt_preview = "\n".join(item["prompt_lines"])
        cards_html.append(f"""
        <article class="card">
          <div class="card-header">
            <div class="card-meta">
              <span class="index-num">#{idx:02d}</span>
              <h2>{item["title"]}</h2>
            </div>
            <div class="badges">{badges_html}</div>
            <p class="subtitle">{item["subtitle"]}</p>
            <div class="stats-row">
              <span>Lines: <strong>{item["num_lines"]}</strong></span>
              <span>Stroke Points: <strong>{item["total_points"]:,}</strong></span>
              <span>Inks: <span class="swatches">{swatches_html}</span></span>
            </div>
          </div>
          <div class="canvas-frame">
            <img src="{item["svg_file"]}" alt="{item["title"]}" loading="lazy">
          </div>
          <div class="card-footer">
            <details>
              <summary>View Input Text ({item["num_lines"]} lines)</summary>
              <pre>{prompt_preview}</pre>
            </details>
            <div class="links">
              <a href="{item["svg_file"]}" target="_blank">Open SVG</a>
              <a href="{item["png_file"]}" target="_blank">Open PNG</a>
            </div>
          </div>
        </article>""")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Handwriting Synthesis — Multi-Feature &amp; Multiline Showcase</title>
  <style>
    :root {{
      --bg: #0b1120;
      --surface: #111827;
      --border: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
      padding: 2.5rem 1.5rem;
    }}
    .container {{ max-width: 1320px; margin: 0 auto; }}
    header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 1.5rem;
      margin-bottom: 2.25rem;
    }}
    h1 {{
      font-size: 2rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      margin-bottom: 0.4rem;
    }}
    .lead {{ color: var(--muted); font-size: 1.05rem; max-width: 820px; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(560px, 1fr));
      gap: 2rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    }}
    .card-header {{ padding: 1.25rem 1.4rem 1rem; }}
    .card-meta {{ display: flex; align-items: center; gap: 0.65rem; margin-bottom: 0.5rem; }}
    .index-num {{
      font-size: 0.78rem;
      font-weight: 700;
      padding: 0.2rem 0.55rem;
      border-radius: 6px;
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
    }}
    .card-header h2 {{ font-size: 1.2rem; font-weight: 700; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.5rem 0; }}
    .badge {{
      font-size: 0.72rem;
      font-weight: 600;
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.06);
      color: #cbd5e1;
      border: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 0.75rem; }}
    .stats-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 1.25rem;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .swatches {{ display: inline-flex; align-items: center; gap: 4px; vertical-align: middle; margin-left: 4px; }}
    .swatch {{
      width: 12px;
      height: 12px;
      border-radius: 50%;
      display: inline-block;
      border: 1px solid rgba(255,255,255,0.3);
    }}
    .canvas-frame {{
      background: #020617;
      padding: 1rem;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: center;
    }}
    .canvas-frame img {{
      width: 100%;
      height: auto;
      border-radius: 8px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
    }}
    .card-footer {{
      padding: 0.9rem 1.4rem;
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 1rem;
      font-size: 0.85rem;
    }}
    details summary {{ cursor: pointer; color: var(--accent); font-weight: 600; }}
    details pre {{
      margin-top: 0.6rem;
      background: #020617;
      padding: 0.75rem;
      border-radius: 8px;
      color: #e2e8f0;
      font-family: ui-monospace, Consolas, monospace;
      font-size: 0.78rem;
      overflow-x: auto;
    }}
    .links {{ display: flex; gap: 0.75rem; flex-shrink: 0; }}
    .links a {{
      color: #e2e8f0;
      text-decoration: none;
      padding: 0.3rem 0.65rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .links a:hover {{ border-color: var(--accent); color: var(--accent); }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Handwriting Synthesis Showcase</h1>
      <p class="lead">Curated multiline vector synthesis specimens demonstrating writer style priming, inline multi-color word highlighting, notebook/grid/parchment stationery, legibility &amp; nib-pressure modulation, and dwell-governed robustness.</p>
    </header>
    <section class="grid">
      {"".join(cards_html)}
    </section>
  </div>
</body>
</html>
"""
    (SHOWCASE_DIR / "index.html").write_text(html, encoding="utf-8")

    # 2. Markdown Catalog
    md_lines = [
        "# Handwriting Synthesis Showcase",
        "",
        "Curated multiline SVG + PNG specimens highlighting distinct handwriting styles, inline multi-color word highlighting, stationery templates, pen-width pressure physics, and dwell-governed sequence stability.",
        "",
        "Open `index.html` in any browser for the interactive side-by-side showcase gallery.",
        "",
        "| # | Showcase | Lines | Points | Features | Files |",
        "| :--- | :--- | :---: | :---: | :--- | :--- |",
    ]
    for idx, item in enumerate(metadata, start=1):
        feats = ", ".join(item["badges"])
        files = f"[SVG]({item['svg_file']}) · [PNG]({item['png_file']})"
        md_lines.append(
            f"| {idx:02d} | **{item['title']}** — {item['subtitle']} | {item['num_lines']} | {item['total_points']:,} | {feats} | {files} |"
        )
    md_lines.append("")
    (SHOWCASE_DIR / "README.md").write_text("\n".join(md_lines), encoding="utf-8")
    (SHOWCASE_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


async def render_all_pngs(metadata: list[dict[str, Any]]) -> None:
    """Render each showcase SVG and the master index.html to crisp PNGs via Playwright."""
    print("\nRendering high-resolution PNG previews via Playwright Chromium...", flush=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        for item in metadata:
            svg_path = SHOWCASE_DIR / item["svg_file"]
            png_path = SHOWCASE_DIR / item["png_file"]
            page = await browser.new_page(viewport={"width": item["width"], "height": item["height"]}, device_scale_factor=2)
            await page.goto(f"file:///{svg_path.resolve().as_posix()}")
            await page.screenshot(path=str(png_path))
            await page.close()
            print(f"  Captured {png_path.name} ({item['width']}x{item['height']} @2x)", flush=True)

        # Capture full showcase gallery overview
        gallery_page = await browser.new_page(viewport={"width": 1380, "height": 900})
        await gallery_page.goto(f"file:///{(SHOWCASE_DIR / 'index.html').resolve().as_posix()}")
        await gallery_page.wait_for_timeout(500)
        await gallery_page.screenshot(path=str(SHOWCASE_DIR / "gallery_overview.png"), full_page=True)
        await gallery_page.close()
        await browser.close()
    print("Captured gallery_overview.png!", flush=True)


def main() -> int:
    model_dir = HWS_DIR / "checkpoints" / "pretrained"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading PretrainedGravesSynthesis on {device}...", flush=True)
    synth = PretrainedGravesSynthesis(model_dir, device=device, bias=0.85)

    specs = build_showcase_specs()
    metadata = synthesize_pages(synth, specs)
    write_gallery_and_readme(metadata)
    asyncio.run(render_all_pngs(metadata))
    print(f"\nDONE! Showcase suite generated at: {SHOWCASE_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
