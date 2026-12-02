"""Generate a writer-primed multi-line showcase example (09_writer_primed_consistency)."""

import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from playwright.async_api import async_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "Handrwitten"))

from hws.pretrained_model import PretrainedGravesSynthesis
from hws.render import InkStyle, PageLayout, render_page

STYLES_DIR = REPO_ROOT / "Handrwitten" / "datas" / "styles"
OUT_DIR = REPO_ROOT / "outputs" / "showcase_examples"


async def render_png(svg_path: Path, png_path: Path):
    s = svg_path.read_text(encoding="utf-8")
    m = re.search(r'viewBox="([^"]+)"', s)
    if m:
        parts = [float(x) for x in m.group(1).split()]
        w, h = max(600, int(parts[2])), max(250, int(parts[3]))
    else:
        w, h = 900, 320
    async with async_playwright() as p:
        b = await p.chromium.launch()
        page = await b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
        html = f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:white;"><div style="width:{w}px;height:{h}px;">{s}</div></body></html>'
        await page.set_content(html)
        await page.screenshot(path=str(png_path), full_page=True)
        await b.close()


def main():
    primes_meta = json.loads((STYLES_DIR / "iam_primes.json").read_text(encoding="utf-8"))
    primes_npz = np.load(STYLES_DIR / "iam_primes.npz")

    # Use prime_0 (writer=a01-000u, clean IAM writer sample)
    chosen = primes_meta[0]
    p_text = chosen["text"]
    p_pts = primes_npz[chosen["key"]]
    print(f"Using IAM writer prime: {chosen['writer_id']} ({p_text!r}, {len(p_pts)} pts)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synth = PretrainedGravesSynthesis(REPO_ROOT / "Handrwitten" / "checkpoints" / "pretrained", device=device)

    lines = [
        "Deep cobalt waters mirror the starry night,",
        "Where emerald leaves whisper in quiet delight.",
        "Crimson roses bloom beneath the golden sun,",
        "And violet twilight shows the journey is done.",
    ]

    pts_list = []
    for i, text in enumerate(lines):
        pts = synth.generate(
            text=text,
            bias=0.8,
            seed=21,
            temp=0.35,
            max_steps=max(1200, len(text) * 35),
            prime_text=p_text,
            prime_points=p_pts,
        )
        if pts.shape[1] == 2:
            pts = np.hstack([pts, np.zeros((len(pts), 1), dtype=np.float32)])
        pts_list.append(pts)
        print(f"  Line {i+1}: {len(pts)} pts, x_span={pts[:,0].max()-pts[:,0].min():.1f}", flush=True)

    styles = [
        InkStyle(color="#1e40af", width=1.7, background="#fdfdf8", bezier=True),
        InkStyle(color="#047857", width=1.7, background="#fdfdf8", bezier=True),
        InkStyle(color="#b91c1c", width=1.7, background="#fdfdf8", bezier=True),
        InkStyle(color="#6b21a8", width=1.7, background="#fdfdf8", bezier=True),
    ]
    max_w = max(float(p[:, 0].max() - p[:, 0].min()) for p in pts_list if len(p) > 0)
    layout = PageLayout(
        ruled=True,
        margin_rule=True,
        line_height=52.0,
        margin_top=65.0,
        margin_left=60.0,
        width=max(700.0, float(np.ceil((60.0 + max_w + 40.0) / 10.0) * 10.0)),
        height=320.0,
        rule_color="#c9d6e3",
        margin_rule_color="#fca5a5",
    )

    svg = render_page(pts_list, layout=layout, style=styles, seed=101)
    svg_path = OUT_DIR / "09_writer_primed_consistency.svg"
    png_path = OUT_DIR / "09_writer_primed_consistency.png"
    svg_path.write_text(svg, encoding="utf-8")
    asyncio.run(render_png(svg_path, png_path))
    print(f"Saved {svg_path.name} and {png_path.name}", flush=True)


if __name__ == "__main__":
    main()
