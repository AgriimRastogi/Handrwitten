import sys
from pathlib import Path
import torch
import numpy as np

ROOT_DIR = Path.cwd()
HANDWRITTEN_DIR = ROOT_DIR / "Handrwitten"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(HANDWRITTEN_DIR))

from hws.pretrained_model import PretrainedGravesSynthesis
from hws.render import split_strokes, path_data, bounding_box

checkpoint_dir = HANDWRITTEN_DIR / "checkpoints" / "pretrained"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PretrainedGravesSynthesis(checkpoint_dir, device=device)

prompts = [
    ("hello world HHHHHHHHH", "outputs/governed_hhhhh"),
    ("// // /", "outputs/governed_slashes")
]

for text, out_prefix in prompts:
    print(f"\n=======================================================")
    print(f"Testing prompt: {repr(text)}")
    
    # Synthesize with style 9 (seed 21)
    coords = model.generate(text=text, bias=0.85, seed=21)
    print(f"Output coords shape: {coords.shape}")
    
    # Render SVG
    min_x, min_y, max_x, max_y = bounding_box(coords)
    w_span = max(60.0, max_x - min_x)
    h_span = max(35.0, max_y - min_y)
    pad_x = 24.0
    pad_y = 18.0
    canvas_w = w_span + pad_x * 2.0
    canvas_h = h_span + pad_y * 2.0
    shift_x = pad_x - min_x
    shift_y = pad_y + max_y
    view_box = f"0 0 {canvas_w:.1f} {canvas_h:.1f}"

    svg_paths = []
    stroke_list = split_strokes(coords)
    print(f"Strokes: {len(stroke_list)}, total points: {len(coords)}")
    
    for stk in stroke_list:
        transformed = stk.copy()
        transformed[:, 0] += shift_x
        transformed[:, 1] = shift_y - transformed[:, 1]  # Flip Y for SVG
        d = path_data(transformed)
        svg_paths.append(f'<path d="{d}" fill="none" stroke="#111827" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round" />')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}" width="{canvas_w:.1f}" height="{canvas_h:.1f}" style="background:#ffffff;">
{''.join(svg_paths)}
</svg>'''
    
    svg_path = Path(f"{out_prefix}.svg")
    svg_path.write_text(svg, encoding="utf-8")
    print(f"Saved SVG to {svg_path} (viewBox={view_box})")
