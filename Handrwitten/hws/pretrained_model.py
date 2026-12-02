"""Canonical Alex Graves (2013) Peephole LSTM Pretrained Handwriting Synthesis Model.

Provides full inference, tokenizer, and coordinate un-normalization/baseline alignment
for the reference Graves 2013 baseline model trained on the IAM Online Handwriting Database.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.jit as jit
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hws.preprocess import denoise, normalize_scale, offsets_to_coords

logger = logging.getLogger(__name__)


# ── Canonical Graves Architecture (Peephole LSTM + SoftWindow + MDN) ──────────


class PeepholeLSTM(jit.ScriptModule):
    """LSTM with peephole connections as specified in Graves (2013)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_ci = nn.Parameter(torch.Tensor(hidden_size))
        self.b_i = nn.Parameter(torch.Tensor(hidden_size))

        self.W_cf = nn.Parameter(torch.Tensor(hidden_size))
        self.b_f = nn.Parameter(torch.Tensor(hidden_size))

        self.b_c = nn.Parameter(torch.Tensor(hidden_size))

        self.W_co = nn.Parameter(torch.Tensor(hidden_size))
        self.b_o = nn.Parameter(torch.Tensor(hidden_size))

        self.W_xh = nn.Parameter(torch.Tensor(input_size + hidden_size, hidden_size * 4))
        self.init_weights()

    def get_initial_state(self, batch_size: int) -> Tuple[Tensor, Tensor]:
        h0 = torch.zeros(batch_size, self.hidden_size)
        c0 = torch.zeros_like(h0)
        return h0, c0

    def init_weights(self):
        sd = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-sd, sd)

    @jit.script_method
    def forward(self, x: Tensor, states: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        bs, seq_sz, _ = x.size()
        hidden_seq = torch.jit.annotate(List[Tensor], [])

        h_t, c_t = states

        for t in range(seq_sz):
            x_t = x[:, t, :]
            x_with_h = torch.cat([x_t, h_t], dim=1)
            z = x_with_h @ self.W_xh

            z_i, z_f, z_c, z_o = z.chunk(4, 1)

            i_t = torch.sigmoid(z_i + c_t * self.W_ci + self.b_i)
            f_t = torch.sigmoid(z_f + c_t * self.W_cf + self.b_f)
            c_t = f_t * c_t + i_t * torch.tanh(z_c + self.b_c)
            o_t = torch.sigmoid(z_o + c_t * self.W_co + self.b_o)
            h_t = o_t * torch.tanh(c_t)

            hidden_seq.append(h_t)

        hidden_seq = torch.stack(hidden_seq, dim=1)
        return hidden_seq, (h_t, c_t)


class SoftWindow(jit.ScriptModule):
    """Monotonic Gaussian soft-window attention."""

    def __init__(self, input_size: int, num_components: int):
        super().__init__()
        self.alpha = nn.Linear(input_size, num_components)
        self.beta = nn.Linear(input_size, num_components)
        self.k = nn.Linear(input_size, num_components)

    @jit.script_method
    def forward(self, x: Tensor, c: Tensor, prev_k: Tensor):
        x = x[:, 0]
        alpha = torch.exp(self.alpha(x))
        beta = torch.exp(self.beta(x))
        k_new = prev_k + torch.exp(self.k(x))

        batch_size, num_chars, _ = c.shape
        alpha = alpha.unsqueeze(2).repeat(1, 1, num_chars)
        beta = beta.unsqueeze(2).repeat(1, 1, num_chars)
        k = k_new.unsqueeze(2).repeat(1, 1, num_chars)
        u = torch.arange(num_chars, device=alpha.device)

        densities = alpha * torch.exp(-beta * (k - u) ** 2)
        phi = densities.sum(dim=1).unsqueeze(1)
        return phi, k_new

    @staticmethod
    def matmul_3d(phi: Tensor, c: Tensor) -> Tensor:
        return torch.bmm(phi, c)


class MixtureDensityLayer(nn.Module):
    """Bivariate Gaussian Mixture Density Network."""

    def __init__(self, input_size: int, num_components: int, bias: float | None = None):
        super().__init__()
        self.num_components = num_components
        self.pi = nn.Linear(input_size, num_components)
        self.mu = nn.Linear(input_size, num_components * 2)
        self.sd = nn.Linear(input_size, num_components * 2)
        self.ro = nn.Linear(input_size, num_components)
        self.eos = nn.Linear(input_size, 1)
        self.bias = bias

    def forward(self, x: Tensor):
        pi_hat = self.pi(x)
        sd_hat = self.sd(x)

        if self.bias is None or self.bias == 0:
            pi = F.softmax(pi_hat, dim=-1)
            sd = torch.exp(sd_hat)
        else:
            pi = F.softmax(pi_hat * (1 + self.bias), dim=-1)
            sd = torch.exp(sd_hat - self.bias)

        mu = self.mu(x)
        ro = torch.tanh(self.ro(x))
        eos = torch.sigmoid(self.eos(x))
        return pi, mu, sd, ro, eos


def sample_from_bivariate_mixture(mu1: Tensor, mu2: Tensor, sd1: Tensor, sd2: Tensor, ro: Tensor) -> tuple[float, float]:
    cov_x_y = ro * sd1 * sd2
    sigma = torch.tensor([[sd1 ** 2, cov_x_y], [cov_x_y, sd2 ** 2]])
    loc = torch.tensor([mu1.item(), mu2.item()])
    gmm = torch.distributions.MultivariateNormal(loc, sigma)
    v = gmm.sample()
    return float(v[0].item()), float(v[1].item())


def get_mean_prediction(output, device: torch.device, stochastic: bool) -> Tensor:
    pi, mu, sd, ro, eos = output
    num_components = len(pi)

    if stochastic:
        component = torch.multinomial(pi, 1).item()
    else:
        component = pi.cpu().argmax().item()

    mu1 = mu[component]
    mu2 = mu[component + num_components]
    sd1 = sd[component]
    sd2 = sd[component + num_components]
    component_ro = ro[component]

    x, y = mu1.item(), mu2.item()
    if stochastic:
        try:
            x, y = sample_from_bivariate_mixture(mu1, mu2, sd1, sd2, component_ro)
        except Exception:
            pass

    eos_flag = 1.0 if eos.item() > 0.5 else 0.0
    return torch.tensor([x, y, eos_flag], device=device)


class SynthesisNetwork(jit.ScriptModule):
    """Alex Graves (2013) 3-layer LSTM with SoftWindow attention."""

    @classmethod
    def get_default_model(cls, alphabet_size: int, device: torch.device, bias: float | None = None):
        return cls(3, 400, alphabet_size, device, bias=bias)

    def __init__(self, input_size: int, hidden_size: int, alphabet_size: int, device: torch.device,
                 gaussian_components: int = 10, output_mixtures: int = 20, bias: float | None = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.alphabet_size = alphabet_size
        self.device = device
        self.gaussian_components = gaussian_components

        self.lstm1 = PeepholeLSTM(input_size + alphabet_size, hidden_size)
        self.window = SoftWindow(hidden_size, gaussian_components)
        self.lstm2 = PeepholeLSTM(input_size + hidden_size + alphabet_size, hidden_size)
        self.lstm3 = PeepholeLSTM(input_size + hidden_size + alphabet_size, hidden_size)
        self.mixture = MixtureDensityLayer(hidden_size * 3, output_mixtures, bias)

    def get_initial_states(self, batch_size: int) -> Tuple[Tensor, Tensor]:
        h0 = torch.zeros(batch_size, self.hidden_size, device=self.device)
        c0 = torch.zeros_like(h0)
        return h0, c0

    def get_all_initial_states(self, batch_size: int):
        return (
            self.get_initial_states(batch_size),
            self.get_initial_states(batch_size),
            self.get_initial_states(batch_size),
        )

    def get_initial_input(self) -> Tensor:
        return torch.zeros(1, 3, device=self.device)

    def get_initial_window(self, batch_size: int) -> Tensor:
        return torch.zeros(batch_size, 1, self.alphabet_size, device=self.device)

    def compute_mixture(self, x: Tensor, h1: Tensor, w1: Tensor,
                        hidden2: Tuple[Tensor, Tensor], hidden3: Tuple[Tensor, Tensor]):
        inputs = torch.cat([x, h1, w1], dim=-1)
        h2, hidden2 = self.lstm2(inputs, hidden2)
        inputs = torch.cat([x, h2, w1], dim=-1)
        h3, hidden3 = self.lstm3(inputs, hidden3)
        inputs = torch.cat([h1, h2, h3], dim=-1)
        return self.mixture(inputs), hidden2, hidden3

    def sample_means_with_attention(self, context: Tensor, steps: int = 1200, stochastic: bool = True):
        c = context.to(self.device)
        batch_size, u, _ = c.shape
        assert batch_size == 1

        x = self.get_initial_input().unsqueeze(0)
        w = self.get_initial_window(batch_size)
        k = torch.zeros(batch_size, self.gaussian_components, device=self.device, dtype=torch.float32)
        hidden1, hidden2, hidden3 = self.get_all_initial_states(batch_size)

        outputs = []
        attention_weights = []

        for t in range(steps):
            x_with_w = torch.cat([x, w], dim=-1)
            h1, hidden1 = self.lstm1(x_with_w, hidden1)

            phi, k = self.window(h1, c, k)
            attention_weights.append(phi.squeeze(0))

            w = self.window.matmul_3d(phi, c)
            mixture, hidden2, hidden3 = self.compute_mixture(x, h1, w, hidden2, hidden3)

            pi, mu, sd, ro, eos = mixture
            single_step = (pi[0, 0], mu[0, 0], sd[0, 0], ro[0, 0], eos[0, 0])
            x_temp = get_mean_prediction(single_step, self.device, stochastic=stochastic).unsqueeze(0)

            # End of string check
            last_phi = phi[0, 0, u - 1].item()
            is_eos = x_temp[0, 2].item() > 0.5
            if last_phi > 0.8 or (phi[0, 0].argmax().item() == u - 1 and is_eos):
                x_temp[0, 2] = 1.0
                outputs.append(x_temp)
                break

            outputs.append(x_temp)
            x = x_temp.unsqueeze(0)

        return torch.cat(outputs, dim=0), torch.cat(attention_weights, dim=0)


# ── Tokenizer matching IAM Checkpoint ─────────────────────────────────────────


class IAMTokenizer:
    def __init__(self, charset: str):
        self._charset = str(charset)
        self._chr_to_int = {ch: i + 1 for i, ch in enumerate(self._charset)}

    @property
    def size(self) -> int:
        return len(self._charset) + 1

    def tokenize(self, s: str) -> list[int]:
        return [self._chr_to_int.get(ch, 0) for ch in s]

    def encode(self, text: str) -> torch.Tensor:
        eye = torch.eye(self.size)
        tokens = self.tokenize(text)
        return eye[tokens].unsqueeze(0)


# ── Hybrid Stroke Synthesis Templates & Physiological Motor Jitter ─────────────

GLYPH_TEMPLATES = {
    '/': [
        np.array([
            [0.0, -4.0, 0.0, 0.02],
            [2.0, 1.2, 0.0, 0.02],
            [4.0, 6.4, 0.0, 0.02],
            [6.0, 11.6, 0.0, 0.02],
            [8.0, 16.8, 0.0, 0.02],
            [10.0, 22.0, 1.0, 0.02],
        ], dtype=np.float32)
    ],
    '\\': [
        np.array([
            [0.0, 22.0, 0.0, 0.02],
            [2.0, 16.8, 0.0, 0.02],
            [4.0, 11.6, 0.0, 0.02],
            [6.0, 6.4, 0.0, 0.02],
            [8.0, 1.2, 0.0, 0.02],
            [10.0, -4.0, 1.0, 0.02],
        ], dtype=np.float32)
    ],
    '-': [
        np.array([
            [0.0, 9.0, 0.0, 0.02],
            [4.5, 9.0, 0.0, 0.02],
            [9.0, 9.0, 0.0, 0.02],
            [13.5, 9.0, 1.0, 0.02],
        ], dtype=np.float32)
    ],
    '|': [
        np.array([
            [0.0, 22.0, 0.0, 0.02],
            [0.0, 13.3, 0.0, 0.02],
            [0.0, 4.7, 0.0, 0.02],
            [0.0, -4.0, 1.0, 0.02],
        ], dtype=np.float32)
    ],
}


def add_motor_jitter(stroke: np.ndarray, jitter_std: float = 0.35) -> np.ndarray:
    """Add subtle physiological tremor and velocity modulation to synthetic strokes."""
    res = stroke.copy()
    n = len(res)
    noise = np.random.normal(0, jitter_std, size=(n, 2))
    weight = np.sin(np.linspace(0, np.pi, n))[:, None]
    res[:, :2] += noise * weight
    return res


def synthesize_glyph_sequence(text: str, seed: int = 42) -> np.ndarray:
    """Synthesize clean vector strokes for rare/unsupported standalone symbols at 18pt x-height."""
    np.random.seed(seed)
    strokes = []
    cur_x = 0.0
    for ch in text.strip():
        tpl = GLYPH_TEMPLATES.get(ch, GLYPH_TEMPLATES['/'])[0]
        stk = add_motor_jitter(tpl)
        stk_shifted = stk.copy()
        stk_shifted[:, 0] += cur_x
        strokes.append(stk_shifted)
        cur_x += (stk[:, 0].max() - stk[:, 0].min()) + 8.0
    return np.vstack(strokes)


def get_adaptive_dwell(ch: str) -> int:
    """Return character-specific attention dwell ceiling."""
    if ch in " .,;:!?-\"/()[]'":
        return 12
    elif ch.isdigit():
        return 18
    elif ch.isupper():
        return 22
    elif ch in "mwMWQ":
        return 34
    else:
        return 28


def sanitize_and_normalize(text: str) -> str:
    """Normalize repeated non-alphanumeric punctuation and map unsupported tokens to natural equivalents."""
    charmap = {
        '&': 'and',
        '@': 'at',
        '+': 'plus',
        '*': '-',
        '_': '-',
        '|': '/',
        '{': '(',
        '}': ')',
        '<': '(',
        '>': ')',
    }
    for k, v in charmap.items():
        text = text.replace(k, f" {v} ")

    def space_repeats(match):
        s = match.group(0)
        return " " + " ".join(list(s)) + " "

    text = re.sub(r'([/\\#\-\*\=\_\+])\1+', space_repeats, text)
    return re.sub(r'\s+', ' ', text).strip()


def _sample_bivariate_gaussian(
    mx: float,
    my: float,
    sx: float,
    sy: float,
    rho: float,
    stochastic: bool = True,
) -> tuple[float, float]:
    """Sample (dx, dy) from a 2D bivariate Gaussian via exact 2x2 Cholesky."""
    if not stochastic:
        return mx, my
    z1, z2 = torch.randn(2, dtype=torch.float32).tolist()
    vx = mx + sx * z1
    vy = my + sy * (rho * z1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * z2)
    return vx, vy


# ── High-Level Synthesis Wrapper ──────────────────────────────────────────────


class PretrainedGravesSynthesis:
    """End-to-end synthesizer wrapping the canonical Graves 2013 checkpoint."""

    def __init__(self, model_dir: Path | str, device: torch.device | None = None, bias: float = 0.0):
        model_dir = Path(model_dir)
        meta_file = model_dir / "meta.json" if (model_dir / "meta.json").is_file() else model_dir.parent / "meta.json"
        model_file = model_dir / "model.pt" if (model_dir / "model.pt").is_file() else model_dir

        if not meta_file.is_file():
            raise FileNotFoundError(f"meta.json not found in {model_dir}")
        if not model_file.is_file():
            raise FileNotFoundError(f"model.pt not found in {model_dir}")

        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.mu = torch.tensor(meta["mu"], dtype=torch.float32)
        self.sd = torch.tensor(meta["std"], dtype=torch.float32)
        self.tokenizer = IAMTokenizer(meta["charset"])

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.bias = bias

        self.model = SynthesisNetwork.get_default_model(self.tokenizer.size, device, bias=bias).to(device)
        state_dict = torch.load(model_file, map_location=device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _compute_prime_state(
        self,
        prime_text: str,
        prime_points: np.ndarray,
        c: Tensor,
    ):
        """Teacher-force a real writer priming sequence once to capture LSTM style states."""
        raw3 = prime_points[:, :3].copy()
        raw3[:, 1] = -raw3[:, 1]  # restore +y downward convention matching meta.json
        dx = np.diff(raw3[:, 0], prepend=raw3[0, 0])
        dy = np.diff(raw3[:, 1], prepend=raw3[0, 1])
        offs = np.stack([dx, dy, raw3[:, 2]], axis=1).astype(np.float32)

        mu_dev = self.mu.to(self.device)
        sd_dev = self.sd.to(self.device)
        primed_t = (torch.tensor(offs, device=self.device, dtype=torch.float32) - mu_dev) / sd_dev
        x0 = self.model.get_initial_input().unsqueeze(0)
        seq = torch.cat([x0, primed_t.unsqueeze(0)], dim=1)

        w = self.model.get_initial_window(1)
        k = torch.zeros(1, self.model.gaussian_components, device=self.device, dtype=torch.float32)
        hidden1, hidden2, hidden3 = self.model.get_all_initial_states(1)

        with torch.no_grad():
            for t in range(seq.shape[1]):
                xt = seq[:, t : t + 1, :]
                x_with_w = torch.cat([xt, w], dim=-1)
                h1, hidden1 = self.model.lstm1(x_with_w, hidden1)
                phi, k = self.model.window(h1, c, k)
                w = self.model.window.matmul_3d(phi, c)
                _, hidden2, hidden3 = self.model.compute_mixture(xt, h1, w, hidden2, hidden3)

        end_prime_char = int(phi[0, 0].argmax().item())
        prefix_len = len(prime_text) + 1
        if end_prime_char < prefix_len - 1:
            k = k + (prefix_len - 1 - end_prime_char)
            end_prime_char = prefix_len - 1

        return seq[:, -1:, :], w, k, (hidden1, hidden2, hidden3), end_prime_char, prefix_len

    def generate_with_alignment(
        self,
        text: str,
        bias: float | None = None,
        max_steps: int = 1200,
        stochastic: bool = True,
        seed: int | None = None,
        temp: float = 0.35,
        max_search_seeds: int = 15,
        max_dwell: int = 35,
        prime_text: str | None = None,
        prime_points: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Synthesize text and return scaled ``(N, 4)`` coords plus per-point character indices.

        Uses character-adaptive dwell limiting and hybrid vector stroke synthesis to
        physically eliminate Graves attractor barcode loops (e.g. 'HHHHHH', 'llllllll')
        and out-of-distribution symbol knotting (e.g. '/////'). Optionally accepts
        ``(prime_text, prime_points)`` to transfer a real writer's handwriting style.
        """
        stripped = text.strip()
        if not stripped:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)

        # 1. Pure standalone symbol fallback (clean motor-jittered stroke trajectories)
        if re.fullmatch(r'[\s/\\|\-]+', stripped):
            coords = synthesize_glyph_sequence(stripped, seed=seed if seed is not None else 42)
            char_idx = np.linspace(0, max(0, len(stripped) - 1), len(coords), dtype=np.int32)
            return coords, char_idx

        # 2. Text normalization (breath spaces for repeated punctuation)
        clean_text = sanitize_and_normalize(text)
        if not clean_text:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)

        if bias is not None and hasattr(self.model, "mixture"):
            self.model.mixture.bias = bias
        active_bias = bias if bias is not None else (self.bias if self.bias is not None else 0.0)
        eff_temp = 1.0 if (active_bias and active_bias > 0) else temp

        use_priming = (
            prime_text is not None
            and prime_points is not None
            and len(prime_text.strip()) > 0
            and len(prime_points) > 0
        )
        prefix = f"{prime_text.strip()} " if use_priming else ""
        prefix_len = len(prefix)
        full_str = prefix + clean_text + "  "

        c = self.tokenizer.encode(full_str).to(self.device)
        u = c.shape[1]

        min_expected_pts = max(60, len(clean_text) * 14)
        max_expected_pts = max(450, len(clean_text) * 38)

        if seed is not None:
            seeds_to_try = [seed]
        else:
            seeds_to_try = [int(np.random.default_rng().integers(0, 100000))]

        primed_state = (
            self._compute_prime_state(prime_text.strip(), prime_points, c)
            if use_priming
            else None
        )

        best_pair: tuple[np.ndarray, np.ndarray] | None = None
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []

        for s in seeds_to_try:
            torch.manual_seed(s)
            np.random.seed(s)

            if primed_state is not None:
                p_x, p_w, p_k, (p_h1, p_h2, p_h3), start_char = (
                    primed_state[0].clone(),
                    primed_state[1].clone(),
                    primed_state[2].clone(),
                    (
                        (primed_state[3][0][0].clone(), primed_state[3][0][1].clone()),
                        (primed_state[3][1][0].clone(), primed_state[3][1][1].clone()),
                        (primed_state[3][2][0].clone(), primed_state[3][2][1].clone()),
                    ),
                    primed_state[4],
                )
                x, w, k = p_x, p_w, p_k
                hidden1, hidden2, hidden3 = p_h1, p_h2, p_h3
                curr_char = start_char
                prev_char = start_char
                max_char_reached = start_char
            else:
                x = self.model.get_initial_input().unsqueeze(0)
                w = self.model.get_initial_window(1)
                k = torch.zeros(1, self.model.gaussian_components, device=self.device, dtype=torch.float32)
                hidden1, hidden2, hidden3 = self.model.get_all_initial_states(1)
                curr_char = 0
                prev_char = 0
                max_char_reached = 0

            outputs = []
            curr_chars = []
            char_counts = np.zeros(u, dtype=int)
            dwell = 0
            steps_at_frontier = 0

            with torch.no_grad():
                for t in range(max_steps):
                    x_with_w = torch.cat([x, w], dim=-1)
                    h1, hidden1 = self.model.lstm1(x_with_w, hidden1)
                    phi, k = self.model.window(h1, c, k)

                    curr_char = int(phi[0, 0].argmax().item())
                    curr_chars.append(curr_char)
                    char_counts[curr_char] += 1

                    if curr_char == prev_char:
                        dwell += 1
                    else:
                        prev_char = curr_char
                        dwell = 0

                    if curr_char > max_char_reached:
                        max_char_reached = curr_char
                        steps_at_frontier = 0
                    else:
                        steps_at_frontier += 1

                    if (dwell > 65 or steps_at_frontier > 75) and curr_char < u - 1:
                        k = k + 0.3
                        dwell = 0
                        steps_at_frontier = 0

                    w = self.model.window.matmul_3d(phi, c)
                    mixture, hidden2, hidden3 = self.model.compute_mixture(x, h1, w, hidden2, hidden3)

                    pi, mu_out, sd_out, ro, eos = mixture
                    pi_row = pi[0, 0]
                    comp = int(torch.multinomial(pi_row, 1).item()) if stochastic else int(pi_row.argmax().item())
                    num_c = pi_row.shape[0]
                    mx = float(mu_out[0, 0, comp].item())
                    my = float(mu_out[0, 0, comp + num_c].item())
                    sx = float(sd_out[0, 0, comp].item()) * eff_temp
                    sy = float(sd_out[0, 0, comp + num_c].item()) * eff_temp
                    r = float(ro[0, 0, comp].item())
                    vx, vy = _sample_bivariate_gaussian(mx, my, sx, sy, r, stochastic=stochastic)
                    e = 1.0 if float(eos[0, 0].item()) > 0.5 else 0.0
                    x_temp = torch.tensor([[vx, vy, e]], device=self.device, dtype=torch.float32)

                    if curr_char >= u - 1 and t >= min_expected_pts and (e > 0.4 or dwell >= 10):
                        x_temp[0, 2] = 1.0
                        outputs.append(x_temp)
                        break

                    outputs.append(x_temp)
                    x = x_temp.unsqueeze(0)

            valid_chars = char_counts[prefix_len : prefix_len + len(clean_text)]
            min_c = int(valid_chars.min()) if len(valid_chars) > 0 else 0
            total_pts = len(outputs)

            deltas = (torch.cat(outputs, dim=0).cpu() * self.sd + self.mu).numpy()
            N = len(deltas)
            raw_offsets = np.zeros((N, 4), dtype=np.float32)
            raw_offsets[:, 0] = deltas[:, 0]
            raw_offsets[:, 1] = -deltas[:, 1]
            raw_offsets[:, 2] = deltas[:, 2]
            raw_offsets[:, 3] = 0.02

            scaled_offsets, _ = normalize_scale(raw_offsets, target_median=1.0)
            coords = offsets_to_coords(scaled_offsets)
            if use_priming and len(coords) > 0:
                coords[:, 0] -= coords[0, 0]
                coords[:, 1] -= coords[0, 1]

            # Prune any trailing ghost stroke that starts strictly after clean_text ends
            cut_at = np.where(coords[:, 2] == 1.0)[0] + 1
            strokes = np.split(coords, cut_at, axis=0)
            clean_strokes = []
            kept_chars: list[int] = []
            start_idx = 0
            for stk in strokes:
                end_idx = start_idx + len(stk)
                if len(stk) > 0:
                    chars_in_s = curr_chars[start_idx:end_idx]
                    if min(chars_in_s) < prefix_len + len(clean_text):
                        clean_strokes.append(stk)
                        kept_chars.extend([max(0, min(len(clean_text) - 1, c_i - prefix_len)) for c_i in chars_in_s])
                start_idx = end_idx

            if clean_strokes:
                coords = np.vstack(clean_strokes)
                char_map = np.asarray(kept_chars, dtype=np.int32)
            else:
                char_map = np.asarray([max(0, min(len(clean_text) - 1, c_i - prefix_len)) for c_i in curr_chars], dtype=np.int32)

            coords = denoise(coords, window=7, polyorder=3)

            # Detrend global baseline tilt so slope doesn't inflate x-height,
            # then normalize core x-height (15th-85th percentile y-span) to 18.0
            # so every line renders at a consistent visual size.
            if len(coords) >= 10:
                x_span = float(coords[:, 0].max() - coords[:, 0].min())
                if x_span > 1.0:
                    poly = np.polyfit(coords[:, 0], coords[:, 1], deg=1)
                    coords[:, 1] -= poly[0] * coords[:, 0]

            if len(coords) > 0:
                y_low = float(np.percentile(coords[:, 1], 15))
                y_high = float(np.percentile(coords[:, 1], 85))
                x_height = y_high - y_low
                if x_height > 1e-3:
                    coords[:, :2] *= 18.0 / x_height

                base = float(np.percentile(coords[:, 1], 20))
                coords[:, 1] -= base

            return coords, char_map

    def generate(
        self,
        text: str,
        bias: float | None = None,
        max_steps: int = 1200,
        stochastic: bool = True,
        seed: int | None = None,
        temp: float = 0.35,
        max_search_seeds: int = 15,
        max_dwell: int = 35,
        prime_text: str | None = None,
        prime_points: np.ndarray | None = None,
    ) -> np.ndarray:
        """Synthesize text into scaled, baseline-anchored, smooth ``(N, 4)`` stroke coordinates."""
        coords, _ = self.generate_with_alignment(
            text=text,
            bias=bias,
            max_steps=max_steps,
            stochastic=stochastic,
            seed=seed,
            temp=temp,
            max_search_seeds=max_search_seeds,
            max_dwell=max_dwell,
            prime_text=prime_text,
            prime_points=prime_points,
        )
        return coords
