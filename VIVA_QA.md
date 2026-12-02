# Viva Defense Q&A — Autoregressive Stroke-Level Handwriting Synthesis

> **Student:** Agriim Rastogi (Roll No.: `22515500004`, Enrollment: `1550250261`)  
> **Institution:** GLA University, Greater Noida — B.Tech CSE (AI & ML)

---

### Q1. What problem does this project solve, and why generate strokes instead of images?
- **Answer:** We model **continuous online pen trajectories** $P(\Delta x_t, \Delta y_t, e_t \mid x_{<t}, c)$ conditioned on text characters $c$ via autoregressive sequence generation. Unlike raster GAN/Diffusion models (e.g., HWT, VATr) that produce fixed-resolution pixel patches needing baseline stitching and background blending, stroke-level models emit resolution-independent vector coordinates `M`/`C` SVG paths (~a few KB per page) that scale losslessly, animate stroke-by-stroke, and drive XY pen plotters directly.

### Q2. Why use a recurrent LSTM-MDN instead of a Diffusion or Transformer model in 2026?
- **Answer:** Three practical reasons: **(1) Compute budget** — a 3.76M-parameter 3-layer LSTM runs batch-1 inference comfortably on a laptop CPU (`806.8 steps/s`) or a single 6GB RTX 3050 GPU (`511.4 steps/s`), whereas diffusion sampling requires heavy iterative U-Net passes; **(2) Native sequential state** — continuous pen deltas map naturally onto hidden states for teacher-forced writer priming; **(3) Direct empirical comparison** — we *did* implement and train both a discrete Transformer (`val_loss = 9.0266`) and a Continuous Guided-Attention Transformer (`new_model/best_model.pt`, epoch 19, `test_xy_nll = -0.9110` on `test.h5`), but our student Graves RNN (`best_graves_model.pt`, epoch 20) achieved significantly lower test NLL (`test_xy_nll = -2.3103`), so we serve the Graves architecture and label the Transformer honestly as experimental.

### Q3. Which parts are pretrained vs. built by you?
- **Pretrained weights (`checkpoints/pretrained/model.pt`):** External Alex Graves (2013) 3-layer Peephole LSTM + SoftWindow + 20-component Bivariate MDN (`3,764,151` parameters, `400` hidden units/layer, `80`-token `IAMTokenizer`, converted via `xray_models.py`). It provides learned stroke kinematics.
- **Built by us:**
  1. **IAM-OnDB HDF5 pipeline (`scripts/prepare_data.py`, `hws/dataset.py`, `hws/preprocess.py`):** Processed `10,856` lines into writer-disjoint splits (`8,735` train / `156` writers, `1,028` val / `20` writers, `1,093` test / `20` writers) with Savitzky-Golay (`w=7, p=3`), slant normalization, and arc resampling.
  2. **Inference stabilization (`hws/pretrained_model.py`):** Bias-temperature double-shrinkage guard (`eff_temp=1.0` when `bias > 0`), linear slope detrending (`np.polyfit`), percentile height normalization (`18.0u` via `p85-p15`), removed multi-seed fallback search, and character alignment extraction (`char_map = argmax(phi_t)`).
  3. **Vector SVG composer (`hws/render.py`):** $C^1$ Catmull-Rom cubic Bezier splines, speed-to-pressure ink modulation, multi-line layout jitter, ruled/double-margin/grid paper furniture.
  4. **Web studio + Inline Escape DSL (`web/server.py`, `web/markup.py`, `web/static/*`):** Minimalist plain-text UI paired with an optional backslash escape language (`\c{}`, `\w{}`, `\vwidth{}`, `\s{}`, `\seed{}`, `\double_margin`, `\grid{}`, `\paper{}`, `\prime{}`).
  5. **Training experiments (`hws/graves_model.py`, `new_model/`):** Trained Graves RNN (`best_graves_model.pt`) and Guided-Attention Transformer (`new_model/best_model.pt`).

### Q4. Explain Peephole LSTM, SoftWindow, MDN, and Cholesky in one sentence each.
- **Peephole LSTM:** An LSTM variant where the input, forget, and output gates also read the cell state vector $c_{t-1}/c_t$ directly via element-wise weights $W_{ci}, W_{cf}, W_{co}$, improving precise timing/counting during strokes.
- **SoftWindow:** A monotonic bank of $K=10$ Gaussian attention bumps $\phi_t(u) = \sum_{k=1}^K \alpha_k \exp(-\beta_k(\kappa_k - u)^2)$ whose centers advance forward via $\kappa_t = \kappa_{t-1} + \exp(\hat{\kappa}_t)$ to align pen motion with characters $c_u$.
- **MDN (Mixture Density Network):** A head predicting $M=20$ weighted 2D Gaussians $(\pi_m, \mu_{x,m}, \mu_{y,m}, \sigma_{x,m}, \sigma_{y,m}, \rho_m)$ plus Bernoulli pen-lift probability $e_t$ so the pen can follow multi-modal curved paths instead of averaging left and right strokes into mud.
- **2×2 Cholesky sampling:** Exact transformation of two independent standard normals $(z_1, z_2)$ into correlated pen offsets via $\Delta x = \mu_x + \sigma_x z_1$ and $\Delta y = \mu_y + \sigma_y(\rho z_1 + \sqrt{1-\rho^2} z_2)$ — standard Graves (2013) sampling implemented directly.

### Q5. Why is the input vocabulary `80` in `model.pt` but `78` in `test.h5`?
- **Answer:** The external `meta.json` contains `79` printable characters plus index `0` for unknown tokens (`IAMTokenizer.size = 80`), which sets `lstm1` input width to `3 (stroke) + 80 (window) + 400 (h1) = 483`. Our processed HDF5 dataset (`alphabet.json`) keeps `77` IAM characters plus `pad_index = 0`, giving `vocab_size = 78`.

### Q6. Explain why `bias > 0` plus `temp=0.35` froze generation and how Chart C jumps at `b=0`.
- **Answer:** In Graves sampling, bias scales standard deviations by $\exp(-b)$ (`0.47×` at `b=0.75`). Multiplying by default `temp=0.35` stacked the shrinkage to $0.35 \cdot \exp(-b)$ (`0.17×` at `b=0.75`, `0.08×` at `b=1.5`), starving $(\Delta x, \Delta y)$ steps until the pen froze (e.g., at `bias=1.5`, `"Autoregressive Stroke Synthesis"` stalled at `27/30` chars with a `6904.8u` runaway streak vs. completing `30/30` cleanly with `eff_temp=1.0`). Honestly noting the Chart C cliff at $b=0$: at exact `bias=0`, `pretrained_model.py` line 530 uses `temp=0.35`, jumping to `eff_temp=1.0` for `bias > 0` — smoothing `temp` when `bias=0` or decoupling unbiased `temp` is an easy improvement.

### Q7. Your Chart B earlier normalized `p85-p15` to 18 and checked `p85-p15`. Isn't that circular?
- **Answer:** Yes — re-measuring `p85-p15` after locking `p85-p15` only checks arithmetic, not visual uniformity. So we ran a **non-circular ink-density ablation (E2)** rasterizing SVG strokes and measuring vertical ink FWHM (core body height) across prose and adversarial prompts (`ALL CAPS`, `"a man ran"`, `"high fly glyph jump"`, punctuation): CV dropped from `194.3%` (`48.53 ± 94.31u`) raw to **`21.7%` (`18.56 ± 4.03u`)** with detrending + normalization. It also revealed a real limitation: because percentile height normalization is not a true x-line detector, lines without ascenders (`"a man ran"`) render slightly taller (`21.5u` FWHM), so we name it **Percentile Height Normalization** accurately.

### Q8. What does "Style 1–9" on the website actually control? What is "Style 2"?
- **Answer:** In `web/server.py` (`STYLE_MAP`), options `1–9` map strictly to **fixed PyTorch/NumPy RNG seed presets** (`1:44, 2:54, 3:23, 4:1, 5:19, 6:6, 7:30, 8:11, 9:21`). `"Style 2"` (`Seed 54`) is simply a deterministic random seed that produces a fluent unprimed cursive trajectory — **not** a learned style embedding. True writer style conditioning on the site is performed via `\prime{a01-000u}` (and we renamed the UI dropdown label to **Seed Preset** for honesty).

### Q9. How does writer priming work, and did you test it on truly unseen writers?
- **Answer:** `_compute_prime_state()` prepends `(prime_text + " ")` to the target string and **teacher-forces all `T_prime` ground-truth `(dx, dy, pen_up)` offsets sequentially through `lstm1`, `window`, `lstm2`, `lstm3`** before step `t=0`, warming hidden states and cursor $\kappa$. On **3 strictly disjoint held-out writers in `test.h5`** (27 primed runs across 3 prompts × 3 seeds), priming tracked each writer's actual slant closely: Writer #7 (`-3.27°` ref -> `-3.01° ± 2.62°`), Writer #134 (`+11.54°` ref -> `+10.69° ± 2.67°`), Writer #6 (`+2.52°` ref -> `+0.83° ± 2.17°`), cutting across-seed slant std by ~4× vs. unprimed (`-10.98° ± 11.26°`).

### Q10. Why isn't the RTX 3050 GPU faster than CPU here?
- **Answer:** Because autoregressive decoding runs at **batch size 1** for `800–1,000` sequential steps where step `t+1` depends on `x_t`. Measured across 10 prompts, CPU reached **`806.8 steps/s` median** (`1.239 ms/step`) vs. CUDA **`511.4 steps/s` median** (`1.955 ms/step`), likely because per-step kernel launch/CPU-GPU sync overhead outweighs tensor parallelism at `B=1` (hypothesis, not profiled with Nsight). Batching or `torch.compile` CUDA graphs would be needed for GPU speedups.

### Q11. How do inline escape colors (`\c{crimson}...\c{}`) know which strokes belong to which word?
- **Answer:** `web/markup.py` strips escape tags while tracking each clean character's hex color in `char_colors[]`. During generation, `generate_with_alignment()` records `char_map[t] = argmax(phi_t) - prefix_len` at every step `t`, attributing each sampled point back to its character span color; `web/server.py` splits pen strokes seamlessly across color transitions before emitting SVG `<path>` elements. Plain text triggers zero markup overhead.

### Q12. What caused occasional truncated lines or stalls, and why keep `GLYPH_TEMPLATES`?
- **Answer:** Graves' SoftWindow uses $\kappa_t = \kappa_{t-1} + \exp(\hat{\kappa}_t)$; on rare capital transitions, high bias (`b=1.5`), or OOD tokens (`///`), $\hat{\kappa}_t$ becomes very negative and attention stalls at one character until `max_steps` (`11/12` test lines completed cleanly; `1/12` stalled at seed 44; `0/2` adversarial `all_caps` / `heavy_asc_desc` prompts completed cleanly within 1800 steps). Note that `pretrained_model.py` uses a fixed `dwell > 65 or steps_at_frontier > 75 -> k += 0.3` rule (unused `get_adaptive_dwell` remains legacy code) and rule-based `GLYPH_TEMPLATES` strictly for standalone `[\s/\\|\-]+` punctuation runs.

### Q13. Why aren't you serving the Continuous Guided-Attention Transformer (`new_model`)?
- **Answer:** Although trained for 19 epochs (`val_loss = -0.5439`, `test_total_loss = -0.5583` on `test.h5`), its coordinate likelihood (`test_xy_nll = -0.9110`) lags far behind our trained Graves RNN (`test_xy_nll = -2.3103`), and diagonal guided-attention alone did not converge into stable long cursive strokes at inference time. It is retained strictly as an experimental R&D track.

### Q14. What are the ethical risks of realistic handwriting synthesis?
- **Answer:** Realistic handwriting cloning can be abused for signature forgery or passing off printed/LLM text as handwritten academic coursework. Simple metadata headers or fixed RNG seeds are **not** robust technical safeguards because raster screenshots or stripped SVGs remove them trivially. Responsible deployment requires explicit synthetic disclosure, cryptographic/imperceptible stroke watermarking in future releases, and positioning as an assistive/creative pen-plotter tool rather than biometric impersonation.

### Q15. What are the most concrete next steps after this B.Tech defense?
- **Answer:** **(1) Smooth bias-temperature decoupling** (`eff_temp` at `b=0`); **(2) Live custom priming capture** (note: capturing `5–10+` clean multi-word pen strokes in browser — `1–2` short strokes are expected to under-constrain 400-dim LSTM states); **(3) Longer multi-GPU Transformer/Diffusion training** with pretrained HTR perceptual losses; **(4) Plotter G-Code export** from Bezier strokes.
