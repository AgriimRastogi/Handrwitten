# Defense Topic Script & Live Website Guide (10-Minute Viva Ready)

**Project Title:** Autoregressive Stroke-Level Handwriting Synthesis  
**Presenter:** Agriim Rastogi (`22515500004`, B.Tech CSE — AI & ML, GLA University)

---

## Part 1: Slide-by-Slide Speaking Outline (~7–8 Minutes + Q&A)

### Slide 1 — Title & Scope (20 sec)
- *"Good morning, panel. My project is **Autoregressive Stroke-Level Handwriting Synthesis**. Instead of generating fixed pixel images, our system models how a pen moves point-by-point over time and renders infinitely scalable vector SVG handwriting, accessible through an interactive FastAPI studio with both plain typing and inline escape customization."*

### Slide 2 — Problem Statement, Literature & How the Baseline Model Works (75 sec)
- **Why vector strokes instead of images?** Raster GAN/diffusion approaches (e.g., HWT, VATr) produce fixed-resolution bitmaps that require word stitching and background blending. Generating `(dx, dy, pen_up)` sequences gives lightweight SVGs (~a few KB per page) that scale to any DPI and drive XY pen plotters directly.
- **How Graves (2013) works (walk through the 4-step pipeline diagram):**
  1. **Char Window (`SoftWindow`):** Encodes the input characters (`80` tokens in pretrained `model.pt`) and places 10 Gaussian bumps $\phi_t(u)$ whose centers advance forward via $\kappa_t = \kappa_{t-1} + \exp(\hat{\kappa}_t)$.
  2. **3-Layer Peephole LSTM:** 400 hidden units per layer (`3.76M` total parameters) with cell-state peepholes to track stroke timing.
  3. **20-Component Bivariate MDN:** Outputs 20 weighted 2D Gaussians + Bernoulli pen-lift probability $e_t$ so the pen captures multiple curved choices instead of blurring them together.
  4. **2×2 Cholesky Sampling & SVG:** Samples correlated `(dx, dy)` offsets from the chosen Gaussian, smooths curves with Catmull-Rom cubic Beziers, and flips y to SVG screen space.

### Slide 3 — Dataset, Baseline Provenance & Ownership Boundaries (60 sec)
- **What is pretrained vs. ours (be explicit):**
  - **Pretrained checkpoint (`model.pt`):** External Graves (2013) weights (`3.76M` params, `80`-token `IAMTokenizer`) supply baseline stroke dynamics.
  - **Processed IAM-OnDB corpus (ours):** `10,856` lines across writer-disjoint splits (`train.h5`: `8,735` lines / `156` writers; `val.h5`: `1,028` lines / `20` writers; `test.h5`: `1,093` lines / `20` writers; `78`-char HDF5 alphabet with `pad_index=0`), cleaned using Savitzky-Golay (`w=7, p=3`), slant normalization, and resampling.
  - **Engineering & Web Studio (ours):** Inference guards, detrended percentile scaling, Catmull-Rom Bezier vector engine (`hws/render.py`), FastAPI server + inline escape DSL (`web/markup.py`).
  - **Experimental R&D track (honest negative result):** Trained both a student Graves RNN (`best_graves_model.pt`, epoch 20) and an experimental Continuous Guided-Attention Transformer (`new_model/best_model.pt`, epoch 19). Because the Transformer's held-out coordinate likelihood lagged behind (`-0.91` vs. `-2.31` on `test.h5`) and failed to produce crisp cursive, it is excluded from serving.

### Slide 4 — Quantitative Measurements, Normalization & Stability Fixes (90 sec)
- **Non-circular Scale Normalization Ablation (Panel A):** Measuring rasterized ink-density vertical FWHM across 8 prompts (prose + adversarial classes like ALL CAPS, `"a man ran"`, and punctuation), `detrending + percentile lock` drops height Coefficient of Variation from **`194.3%` raw to `21.7%`**. *(Limitation to volunteer smoothly: since percentile spans `p85-p15` aren't true x-lines, all-lowercase lines without ascenders scale slightly taller.)*
- **Batch-1 Throughput (`steps/sec`, Panel B):** Measured across 10 prompts, CPU ran **`806.8 steps/s` median (`1.24 ms/step`)** vs. CUDA RTX 3050 **`511.4 steps/s` median (`1.96 ms/step`)**. Why? Sequential batch-1 RNN loops likely spend more time on per-step kernel launch/synchronization than compute.
- **Disjoint `test.h5` NLL (Panel C) & TrOCR CER:** On `1,093` unseen-writer lines, student RNN achieves `-2.09` NLL (`-2.31` XY) vs. `-0.56` (`-0.91` XY) for the experimental Transformer.
- **Bias-Temperature Freeze Fix:** Explaining the exact math — bias shrinks $\sigma$ by $\exp(-b)$; stacking default `temp=0.35` compressed variance doubly ($0.35 \cdot \exp(-b)$), causing high-bias freezes (`27/30` stall + runaway at `b=1.5`), whereas setting `eff_temp=1.0` when `bias > 0` restores completion (`30/30`). Plus **`48/48` pytest tests pass**.

### Slide 5 — Dedicated Live Web Studio & Escape Customization (60 sec)
- *"The tool supports two audiences with one interface:*
  - ***Casual users*** *just type plain text and use the top sliders (`Speed`, `Legibility`, `Stroke Width`, `Seed Preset 1–9`, `Ruled`). No special codes are needed.*
  - ***Power users*** *click `{ \ } Codes` or type inline backslash escape sequences directly in the text box — `\c{crimson}...\c{}` for inline word colors (mapped back onto exact strokes using `SoftWindow` `argmax(phi_t)`), `\w{}` or `\vwidth{}` for ink pressure, `\double_margin`, `\grid{20}`, `\paper{cream|aged|forest|blueprint}`, `\label{}`, and `\prime{a01-000u}` for server-side priming."*

### Slide 6 — Unseen Writer Priming & Quantitative Slant Consistency (60 sec)
- **How priming works:** `_compute_prime_state()` prepends `(prime_text + " ")` and teacher-forces all `T_prime` ground-truth offsets through `lstm1`, `window`, `lstm2`, `lstm3` before step `t=0`.
- **Controlled test on strictly unseen `test.h5` writers (writers NOT in `train.h5`):**
  - Unprimed (`Seed Preset 2 -> Seed 54`): slanted `-10.98° ± 11.26°` across 9 runs (`6/9` complete).
  - Priming with unseen Writer `#6` (`+2.5°` ref) gave `+0.83° ± 2.17°` (`9/9` complete); Writer `#7` (`-3.3°` ref) gave `-3.01° ± 2.62°` (`8/9`); Writer `#134` (`+11.5°` ref) gave `+10.69° ± 2.67°` (`7/9`). That cuts cross-seed slant jitter ~4× cleanly while showing occasional completion failures honestly.

### Slide 7 — Limitations, Ethics & Concrete Future Scope (45 sec)
- **Limitations:** `80`-token English Latin inventory; occasional `SoftWindow` attention stalls on high bias/all-caps; percentile norm isn't true x-height; experimental Transformer unconverged.
- **Ethics:** Handwriting synthesis creates academic dishonesty / forgery risks; metadata headers alone don't stop raster spoofing, so practical deployment needs disclosure + cryptographic stroke watermarking rather than claiming biometric security.
- **Future Scope:** Smooth decoupled `bias`/`temp`, live multi-stroke browser priming capture (`5–10+` strokes), full Transformer/Diffusion scaling, and AxiDraw G-Code export.

---

## Part 2: How to Use the Live Website During Demo (`http://127.0.0.1:8006/`)

### Starting / Opening the Studio
If it isn't already running, open a terminal in the project folder and run:
```powershell
$env:PORT="8006"; python web/server.py
```
Wait ~10–12 seconds until `Model loaded successfully!` prints, then open **`http://127.0.0.1:8006/`** in your browser.

### Mode 1: Plain Mode (Zero Code Needed — Show First!)
1. **Top Slider Controls:**
   - **Speed:** Controls live drawing animation speed (`10` = instant display, `2.5–4.0` = pen animation).
   - **Legibility:** Controls `bias` (`0.0` = raw wilder variation, `0.75` = clean sweet spot, `>1.2` = neater but slower/higher risk of stalls).
   - **Stroke Width:** Live SVG ink thickness (`px`) — updates instantly even without re-running synthesis!
   - **Seed Preset (`-` / `1–9`):** Picks a reproducible RNG seed (`2` = seed `54`, `9` = seed `21`, `-` = random).
   - **Ruled:** Toggles blue notebook lines + red margin rule.
2. **Type anything** (e.g. `Hello World!` or multiple lines with `Shift+Enter`), press **`Enter`** or click **`Write!`**.
3. Click the **Download icon (top-left)** to save an infinitely scalable `.svg` vector file.

### Mode 2: Escape Code Mode (Show Power-User Customization!)
1. Click **`{ \ } Codes`** in the top-right to slide open the Escape Code drawer.
2. Click any **Preset Template** to demonstrate full capabilities in one click:
   - **`Study Notes`**: Double-margin warm cream paper, scaled forest heading (`Theorem 1.`), inline crimson & teal highlights, speed-based calligraphic pressure.
   - **`Double Margin Cream`**: Aged ledger paper with multiple colored ink spans and `\t` indent.
   - **`Forest Dark Ink`**: Dark forest green paper `#0f241b` with cream, cyan & amber ink.
   - **`Grid Blueprint`**: Engineering grid paper (`\grid{22}`) with white & cyan strokes.
   - **`IAM Writer Primed`**: Server-side priming switching between IAM writers `a01-000u` and `a01-007w`.
3. **Quick Escape Codes You Can Type Live:**
   - Color one word: `This is \c{crimson}important\c{} today.` (try `blue`, `forest`, `teal`, `gold`, or `#b91c1c`)
   - Paper & margins: Put `\double_margin \paper{cream}` or `\grid{20} \paper{blueprint}` on line 1
   - Heading / width / alignment: `\label{Q1.} \scale{1.2} \w{2.1} Title Text`
   - Pressure pen: `\vwidth{0.45} Smooth ink flow`
   - Exact line seed: `\seed{54}` or preset `\s{2}` or prime `\prime{a01-000u}`
   - Explicit newline in 1-line box: `\n`, blank spacer line: `\br`, literal backslash: `\\`.
