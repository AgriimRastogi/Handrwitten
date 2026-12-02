import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import torch
from hws.alphabet import Alphabet
from hws.render import path_data, split_strokes
from new_model.config import NewModelConfig
from new_model.model import ContinuousGuidedTransformer
from playwright.sync_api import sync_playwright

root_dir = Path(__file__).resolve().parent.parent
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
alphabet = Alphabet.load(root_dir / 'datas/processed/alphabet.json')
config = NewModelConfig.from_config_json(root_dir / 'datas/processed/config.json')
model = ContinuousGuidedTransformer(config).to(device)
ckpt = torch.load(root_dir / 'checkpoints/new_model/best_model.pt', map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

char_ids = alphabet.encode('Hello World')
result = model.generate(torch.tensor([char_ids], device=device), torch.tensor([0], device=device), max_steps=400, bias=1.0)
coords = result['coords']

min_x, min_y = float(coords[:, 0].min()), float(coords[:, 1].min())
max_x, max_y = float(coords[:, 0].max()), float(coords[:, 1].max())
w, h = max(10.0, max_x - min_x), max(10.0, max_y - min_y)
pad = 10.0
vb = f"{min_x - pad} {-max_y - pad} {w + pad * 2} {h + pad * 2}"

d = path_data(coords, bezier=True)
svg = f'<svg viewBox="{vb}" xmlns="http://www.w3.org/2000/svg" width="800" height="300"><rect width="100%" height="100%" fill="#ffffff"/><path d="{d}" stroke="#111827" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'

out_svg = root_dir.parent / 'outputs/new_model_tight.svg'
out_svg.write_text(svg, encoding='utf-8')

p = sync_playwright().start()
b = p.chromium.launch()
page = b.new_page(viewport={'width': 800, 'height': 300})
page.goto('file:///' + str(out_svg).replace('\\', '/'))
page.screenshot(path=str(root_dir.parent / 'outputs/new_model_tight.png'))
b.close()
p.stop()
print('Rendered new_model_tight.png successfully!')
