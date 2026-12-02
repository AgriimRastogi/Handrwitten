"""Tests for inline escape-sequence markup parser and web synthesis API."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from web.markup import align_colors_to_clean_text, parse_markup
import web.server as web_server


def test_plain_text_needs_zero_markup() -> None:
    doc = parse_markup(
        "Hello World!",
        default_style="9",
        default_bias=0.75,
        default_width=1.25,
        default_ruled=False,
    )
    assert not doc.has_markup
    assert len(doc.lines) == 1
    assert doc.lines[0].text == "Hello World!"
    assert doc.lines[0].ink_color == "#111827"
    assert all(c == "#111827" for c in doc.lines[0].char_colors)
    assert doc.ruled is False
    assert doc.background == "#ffffff"


def test_inline_color_spans_and_reset() -> None:
    doc = parse_markup(r"Start \c{crimson}Red Word\c{} end")
    assert doc.has_markup
    assert len(doc.lines) == 1
    line = doc.lines[0]
    assert line.text == "Start Red Word end"

    start_idx = line.text.index("Red Word")
    for idx in range(start_idx, start_idx + len("Red Word")):
        assert line.char_colors[idx] == "#991b1b"
    assert line.char_colors[0] == "#111827"
    assert line.char_colors[-1] == "#111827"


def test_wrapping_preserves_inline_colors() -> None:
    doc = parse_markup(
        r"Alpha \c{blue}Beta Gamma\c{} Delta",
        default_wrap_cols=14,
    )
    assert len(doc.lines) >= 2
    joined = " ".join(l.text for l in doc.lines)
    assert joined == "Alpha Beta Gamma Delta"
    for line in doc.lines:
        assert len(line.text) == len(line.char_colors)
        if "Beta" in line.text:
            b_idx = line.text.index("Beta")
            assert line.char_colors[b_idx] == "#1d4ed8"


def test_temp_vs_tab_and_escaped_backslash_newline() -> None:
    doc = parse_markup(r"\temp{0.42} \b{0} \t Indented and \\n kept")
    assert doc.has_markup
    assert len(doc.lines) == 1
    line = doc.lines[0]
    assert line.temp == 0.42
    assert line.bias == 0.0
    assert line.indent == 28.0
    assert r"\n" in line.text


def test_page_and_line_directives_scope_properly() -> None:
    script = "\n".join([
        r"\double_margin \grid{24} \paper{forest} \lh{60} \wrap{40}",
        r"\label{Title} \align{center} \scale{1.3} \w{2.4} \s{2} \seed{54} Heading",
        r"\prime{a01-000u} \vwidth{0.4} Body line inherits forest cream ink",
        r"\br",
    ])
    doc = parse_markup(script)
    assert doc.double_margin is True
    assert doc.margin_rule is True
    assert doc.ruled is True
    assert doc.grid_spacing == 24.0
    assert doc.background == "#0f241b"
    assert doc.line_height == 60.0
    assert len(doc.lines) == 3

    h_line, b_line, blank_line = doc.lines
    assert h_line.label == "Title"
    assert h_line.align == "center"
    assert h_line.scale == 1.3
    assert h_line.stroke_width == 2.4
    assert h_line.style == "2"
    assert h_line.seed == 54

    # Line-scoped modifiers do not leak to body line
    assert b_line.label is None
    assert b_line.align == "left"
    assert b_line.scale == 1.0
    assert b_line.prime == "a01-000u"
    assert b_line.variable_width is True
    assert b_line.ink_color == "#ede3d1"

    assert blank_line.is_blank is True


def test_align_colors_with_symbol_expansion() -> None:
    raw = "A & B"
    cols = ["#111111", "#111111", "#cc0000", "#111111", "#222222"]
    cleaned, cleaned_cols = align_colors_to_clean_text(raw, cols)
    assert cleaned == "A and B"
    assert len(cleaned) == len(cleaned_cols)
    assert cleaned_cols[2] == "#cc0000"


class _DummySynthesisModel:
    device = "cpu"

    def generate_with_alignment(
        self,
        text: str,
        bias=None,
        max_steps: int = 1200,
        stochastic: bool = True,
        seed=None,
        temp: float = 0.35,
        prime_text=None,
        prime_points=None,
    ):
        n_chars = max(1, len(text))
        pts_per_char = 6
        total = n_chars * pts_per_char
        xs = np.linspace(0.0, n_chars * 12.0, total, dtype=np.float32)
        ys = np.sin(xs * 0.25) * 9.0
        eos = np.zeros(total, dtype=np.float32)
        # Pen-up after every word or final point
        for i in range(1, n_chars):
            if text[i - 1] == " ":
                eos[i * pts_per_char - 1] = 1.0
        eos[-1] = 1.0
        ts = np.linspace(0.0, total * 0.02, total, dtype=np.float32)
        coords = np.stack([xs, ys, eos, ts], axis=1).astype(np.float32)
        char_map = np.repeat(np.arange(n_chars, dtype=np.int32), pts_per_char)
        return coords, char_map


def test_api_synthesize_and_syntax_endpoints() -> None:
    prev_model = web_server.model
    prev_primes = web_server.WRITER_PRIMES
    try:
        web_server.model = _DummySynthesisModel()
        web_server.WRITER_PRIMES = {
            "a01-000u": {
                "key": "prime_0",
                "writer_id": "a01-000u",
                "form_id": "a01-000u",
                "text": "Sample prime",
                "points": np.zeros((10, 4), dtype=np.float32),
            }
        }
        client = TestClient(web_server.app)

        syntax_res = client.get("/api/syntax")
        assert syntax_res.status_code == 200
        assert len(syntax_res.json()["syntax"]) >= 5
        assert syntax_res.json()["primes"][0]["writer_id"] == "a01-000u"

        plain_res = client.post("/api/synthesize", json={"text": "Hello World!"})
        assert plain_res.status_code == 200
        plain_body = plain_res.json()
        assert plain_body["has_markup"] is False
        assert 'class="handwriting-stroke"' in plain_body["svg"]

        markup_res = client.post(
            "/api/synthesize",
            json={
                "text": "\\double_margin \\paper{cream}\n\\label{Note} \\c{crimson}Red\\c{} and \\c{blue}Blue\\c{}"
            },
        )
        assert markup_res.status_code == 200
        body = markup_res.json()
        assert body["has_markup"] is True
        assert body["background"] == "#fdf8ec"
        assert "#991b1b" in body["svg"]
        assert "#1d4ed8" in body["svg"]
        assert ">Note</text>" in body["svg"]
    finally:
        web_server.model = prev_model
        web_server.WRITER_PRIMES = prev_primes
