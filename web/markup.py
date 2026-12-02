"""Inline escape-sequence & programmatic customization parser for the web UI.

Zero syntax is required: plain text passes through identically with default UI
settings. Power users can embed backslash escape directives inside their prompt
(both inline and as header directives) to control colors, stroke weights, pen
pressure, styles, seeds, legibility bias, sampling temperature, IAM writer
priming, scaling, indentation, alignment, line labels, and paper backgrounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional


NAMED_COLORS: dict[str, str] = {
    "ink": "#111827",
    "black": "#111827",
    "charcoal": "#1f2937",
    "blue": "#1d4ed8",
    "navy": "#1e3a8a",
    "royal": "#0066ff",
    "red": "#b91c1c",
    "crimson": "#991b1b",
    "green": "#15803d",
    "forest": "#1b4332",
    "teal": "#0f766e",
    "purple": "#6d28d9",
    "violet": "#5b21b6",
    "sepia": "#5c4033",
    "brown": "#78350f",
    "gold": "#b45309",
    "amber": "#d97706",
    "orange": "#c2410c",
    "gray": "#4b5563",
    "slate": "#475569",
    "cream": "#ede3d1",
    "beige": "#e5d7be",
    "white": "#f8fafc",
    "cyan": "#38bdf8",
}

PAPER_THEMES: dict[str, dict[str, str]] = {
    "white": {
        "bg": "#ffffff",
        "ink": "#111827",
        "rule": "#c9d6e3",
        "margin": "#e8a0a0",
        "grid": "#e2e8f0",
        "label": "#64748b",
    },
    "cream": {
        "bg": "#fdf8ec",
        "ink": "#1c1917",
        "rule": "#d6cfc2",
        "margin": "#dc8a8a",
        "grid": "#ebe4d5",
        "label": "#78716c",
    },
    "ivory": {
        "bg": "#fdf8ec",
        "ink": "#1c1917",
        "rule": "#d6cfc2",
        "margin": "#dc8a8a",
        "grid": "#ebe4d5",
        "label": "#78716c",
    },
    "aged": {
        "bg": "#f4ebd9",
        "ink": "#2c1d11",
        "rule": "#cfbda3",
        "margin": "#c97b70",
        "grid": "#e3d6c0",
        "label": "#6b5344",
    },
    "parchment": {
        "bg": "#f4ebd9",
        "ink": "#2c1d11",
        "rule": "#cfbda3",
        "margin": "#c97b70",
        "grid": "#e3d6c0",
        "label": "#6b5344",
    },
    "mint": {
        "bg": "#eef6f0",
        "ink": "#102a1d",
        "rule": "#bfd6c6",
        "margin": "#d98c8c",
        "grid": "#d5e6da",
        "label": "#476856",
    },
    "dark": {
        "bg": "#0f241b",
        "ink": "#ede3d1",
        "rule": "#254a3a",
        "margin": "#b8766c",
        "grid": "#1b382b",
        "label": "#c9b896",
    },
    "forest": {
        "bg": "#0f241b",
        "ink": "#ede3d1",
        "rule": "#254a3a",
        "margin": "#b8766c",
        "grid": "#1b382b",
        "label": "#c9b896",
    },
    "blueprint": {
        "bg": "#0f2942",
        "ink": "#f0f7ff",
        "rule": "#234b73",
        "margin": "#60a5fa",
        "grid": "#1b3d5e",
        "label": "#93c5fd",
    },
}

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

_CHAR_NORM_MAP: dict[str, str] = {
    "&": " and ",
    "@": " at ",
    "+": " plus ",
    "*": " - ",
    "_": " - ",
    "|": " / ",
    "{": " ( ",
    "}": " ) ",
    "<": " ( ",
    ">": " ) ",
}

_KNOWN_COMMANDS = {
    "ruled",
    "unruled",
    "margin",
    "double_margin",
    "doublemargin",
    "grid",
    "bg",
    "paper",
    "ink",
    "rule_color",
    "grid_color",
    "label_color",
    "lh",
    "line_height",
    "wrap",
    "cols",
    "page_width",
    "jitter",
    "c",
    "color",
    "w",
    "width",
    "s",
    "style",
    "seed",
    "b",
    "bias",
    "legibility",
    "temp",
    "vwidth",
    "pressure",
    "scale",
    "indent",
    "align",
    "label",
    "prime",
    "br",
    "tab",
    "reset",
}

_COMMAND_RE = re.compile(r"^\\([a-zA-Z_]+)(?:\{([^}\n]*)\})?")


def resolve_color(token: str, fallback: str = "#111827") -> str:
    """Resolve a named color or hex string (#rgb / #rrggbb), or return fallback."""
    cleaned = token.strip().lower()
    if not cleaned:
        return fallback
    if cleaned in NAMED_COLORS:
        return NAMED_COLORS[cleaned]
    if _HEX_COLOR_RE.match(cleaned):
        return cleaned
    return fallback


def _parse_bool(arg: Optional[str], default: bool = True) -> bool:
    if arg is None or arg.strip() == "":
        return default
    val = arg.strip().lower()
    if val in {"0", "false", "off", "no"}:
        return False
    if val in {"1", "true", "on", "yes"}:
        return True
    return default


def _clamp_float(arg: Optional[str], low: float, high: float, default: float) -> float:
    if arg is None or arg.strip() == "":
        return default
    try:
        return max(low, min(high, float(arg.strip())))
    except ValueError:
        return default


def _clamp_int(arg: Optional[str], low: int, high: int, default: Optional[int]) -> Optional[int]:
    if arg is None or arg.strip() == "":
        return default
    try:
        return max(low, min(high, int(arg.strip())))
    except ValueError:
        return default


@dataclass
class LineSpec:
    """Fully resolved instructions for synthesizing and laying out one line."""

    text: str
    char_colors: list[str]
    ink_color: str = "#111827"
    stroke_width: float = 1.25
    variable_width: bool = False
    width_contrast: float = 0.4
    style: str = "9"
    seed: Optional[int] = None
    bias: float = 0.75
    temp: float = 0.35
    scale: float = 1.0
    indent: float = 0.0
    align: str = "left"
    label: Optional[str] = None
    prime: Optional[str] = None
    is_blank: bool = False


@dataclass
class DocumentSpec:
    """Page-level layout specification and ordered lines parsed from prompt markup."""

    lines: list[LineSpec] = field(default_factory=list)
    has_markup: bool = False
    background: str = "#ffffff"
    ruled: bool = False
    margin_rule: bool = False
    double_margin: bool = False
    grid_spacing: float = 0.0
    rule_color: str = "#c9d6e3"
    margin_rule_color: str = "#e8a0a0"
    grid_color: str = "#e2e8f0"
    label_color: str = "#64748b"
    line_height: float = 54.0
    wrap_cols: int = 34
    page_width: float = 900.0
    jitter_scale: float = 1.0


@dataclass
class _State:
    ink_color: str
    stroke_width: float
    variable_width: bool
    width_contrast: float
    style: str
    seed: Optional[int]
    bias: float
    temp: float
    scale: float
    indent: float
    align: str
    prime: Optional[str]


def _tokenize_line(
    raw_line: str,
) -> tuple[list[tuple[str, str, Optional[str]]], bool]:
    """Scan one raw line into ('text', ch, None) and ('cmd', name, arg) tokens."""
    tokens: list[tuple[str, str, Optional[str]]] = []
    used_markup = False
    i = 0
    n = len(raw_line)
    while i < n:
        ch = raw_line[i]
        if ch != "\\":
            tokens.append(("text", ch, None))
            i += 1
            continue

        if i + 1 < n and raw_line[i + 1] in ("\\", "{", "}"):
            tokens.append(("text", raw_line[i + 1], None))
            used_markup = True
            i += 2
            continue

        m = _COMMAND_RE.match(raw_line[i:])
        if m and m.group(1).lower() in _KNOWN_COMMANDS:
            cmd = m.group(1).lower()
            arg = m.group(2)
            tokens.append(("cmd", "_tab" if cmd == "tab" else cmd, arg))
            used_markup = True
            i += len(m.group(0))
            continue

        if i + 1 < n and raw_line[i + 1] == "t":
            tokens.append(("cmd", "_tab", None))
            used_markup = True
            i += 2
            continue

        tokens.append(("text", ch, None))
        i += 1
    return tokens, used_markup


def _wrap_colored_chars(
    text: str, colors: list[str], width: int
) -> list[tuple[str, list[str]]]:
    """Word-wrap text while keeping each visible character paired with its color."""
    if len(text) <= width:
        return [(text, colors)]

    words: list[tuple[int, int]] = []
    idx = 0
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        start = idx
        while idx < n and not text[idx].isspace():
            idx += 1
        words.append((start, idx))

    if not words:
        return [(text, colors)]

    wrapped: list[tuple[str, list[str]]] = []
    cur_text: list[str] = []
    cur_cols: list[str] = []
    cur_len = 0

    for w_start, w_end in words:
        w_len = w_end - w_start
        sep = 1 if cur_len > 0 else 0
        if cur_len > 0 and cur_len + sep + w_len > width:
            wrapped.append(("".join(cur_text), cur_cols))
            cur_text = []
            cur_cols = []
            cur_len = 0
            sep = 0

        if sep:
            cur_text.append(" ")
            cur_cols.append(colors[w_start])
            cur_len += 1

        # Split single ultra-long words cleanly at width boundary
        pos = w_start
        while w_end - pos > width and cur_len == 0:
            chunk = pos + width
            wrapped.append((text[pos:chunk], colors[pos:chunk]))
            pos = chunk

        for k in range(pos, w_end):
            cur_text.append(text[k])
            cur_cols.append(colors[k])
            cur_len += 1

    if cur_text:
        wrapped.append(("".join(cur_text), cur_cols))

    return wrapped or [(text, colors)]


def align_colors_to_clean_text(raw_text: str, raw_colors: list[str]) -> tuple[str, list[str]]:
    """Mirror hws.pretrained_model.sanitize_and_normalize while preserving span colors."""
    if not raw_text:
        return "", []

    expanded_chars: list[str] = []
    expanded_cols: list[str] = []
    for ch, col in zip(raw_text, raw_colors):
        rep = _CHAR_NORM_MAP.get(ch)
        if rep is not None:
            for r_ch in rep:
                expanded_chars.append(r_ch)
                expanded_cols.append(col)
        else:
            expanded_chars.append(ch)
            expanded_cols.append(col)

    joined = "".join(expanded_chars)
    repeat_spans = [m.span() for m in re.finditer(r"([/\\#\-\*\=\_\+])\1+", joined)]
    if repeat_spans:
        new_chars: list[str] = []
        new_cols: list[str] = []
        cursor = 0
        for s_start, s_end in repeat_spans:
            new_chars.extend(expanded_chars[cursor:s_start])
            new_cols.extend(expanded_cols[cursor:s_start])
            new_chars.append(" ")
            new_cols.append(expanded_cols[s_start])
            for idx in range(s_start, s_end):
                if idx > s_start:
                    new_chars.append(" ")
                    new_cols.append(expanded_cols[idx])
                new_chars.append(expanded_chars[idx])
                new_cols.append(expanded_cols[idx])
            new_chars.append(" ")
            new_cols.append(expanded_cols[s_end - 1])
            cursor = s_end
        new_chars.extend(expanded_chars[cursor:])
        new_cols.extend(expanded_cols[cursor:])
        expanded_chars = new_chars
        expanded_cols = new_cols

    # Collapse runs of whitespace and strip leading/trailing space
    clean_chars: list[str] = []
    clean_cols: list[str] = []
    prev_space = True  # strips leading whitespace automatically
    for ch, col in zip(expanded_chars, expanded_cols):
        is_sp = ch.isspace()
        if is_sp:
            if not prev_space:
                clean_chars.append(" ")
                clean_cols.append(col)
                prev_space = True
        else:
            clean_chars.append(ch)
            clean_cols.append(col)
            prev_space = False

    if clean_chars and clean_chars[-1] == " ":
        clean_chars.pop()
        clean_cols.pop()

    return "".join(clean_chars), clean_cols


def _apply_directive(
    cmd: str,
    arg: Optional[str],
    doc: DocumentSpec,
    state: _State,
    default_state: _State,
    explicit_colors: set[str],
) -> None:
    """Apply a single directive to doc-level and/or active state."""
    arg_clean = arg.strip() if arg is not None else None

    if cmd == "ruled":
        doc.ruled = _parse_bool(arg_clean, True)
        if not doc.ruled:
            doc.margin_rule = False
            doc.double_margin = False
    elif cmd == "unruled":
        doc.ruled = False
        doc.margin_rule = False
        doc.double_margin = False
    elif cmd == "margin":
        doc.margin_rule = _parse_bool(arg_clean, True)
    elif cmd in ("double_margin", "doublemargin"):
        enabled = _parse_bool(arg_clean, True)
        doc.double_margin = enabled
        if enabled:
            doc.margin_rule = True
            doc.ruled = True
    elif cmd == "grid":
        if arg_clean is not None and arg_clean.lower() in ("off", "false", "0"):
            doc.grid_spacing = 0.0
        else:
            doc.grid_spacing = _clamp_float(arg_clean, 8.0, 80.0, 20.0)
    elif cmd == "paper":
        theme = PAPER_THEMES.get((arg_clean or "").lower())
        if theme:
            doc.background = theme["bg"]
            if "ink" not in explicit_colors:
                default_state.ink_color = theme["ink"]
                state.ink_color = theme["ink"]
            if "rule_color" not in explicit_colors:
                doc.rule_color = theme["rule"]
            if "margin_rule_color" not in explicit_colors:
                doc.margin_rule_color = theme["margin"]
            if "grid_color" not in explicit_colors:
                doc.grid_color = theme["grid"]
            if "label_color" not in explicit_colors:
                doc.label_color = theme["label"]
    elif cmd == "bg":
        if arg_clean and arg_clean.lower() in PAPER_THEMES:
            _apply_directive("paper", arg_clean, doc, state, default_state, explicit_colors)
        elif arg_clean:
            doc.background = resolve_color(arg_clean, doc.background)
    elif cmd == "rule_color" and arg_clean:
        doc.rule_color = resolve_color(arg_clean, doc.rule_color)
        explicit_colors.add("rule_color")
    elif cmd == "grid_color" and arg_clean:
        doc.grid_color = resolve_color(arg_clean, doc.grid_color)
        explicit_colors.add("grid_color")
    elif cmd == "label_color" and arg_clean:
        doc.label_color = resolve_color(arg_clean, doc.label_color)
        explicit_colors.add("label_color")
    elif cmd in ("lh", "line_height"):
        doc.line_height = _clamp_float(arg_clean, 28.0, 120.0, doc.line_height)
    elif cmd in ("wrap", "cols"):
        val = _clamp_int(arg_clean, 12, 80, doc.wrap_cols)
        if val is not None:
            doc.wrap_cols = val
    elif cmd == "page_width":
        doc.page_width = _clamp_float(arg_clean, 500.0, 1600.0, doc.page_width)
    elif cmd == "jitter":
        doc.jitter_scale = _clamp_float(arg_clean, 0.0, 2.5, 1.0)
    elif cmd == "ink":
        if not arg_clean:
            state.ink_color = default_state.ink_color
            explicit_colors.discard("ink")
        else:
            state.ink_color = resolve_color(arg_clean, state.ink_color)
            default_state.ink_color = state.ink_color
            explicit_colors.add("ink")
    elif cmd in ("w", "width"):
        state.stroke_width = (
            default_state.stroke_width
            if not arg_clean
            else _clamp_float(arg_clean, 0.3, 5.0, state.stroke_width)
        )
    elif cmd in ("vwidth", "pressure"):
        if arg_clean and arg_clean.lower() in ("off", "false", "0"):
            state.variable_width = False
        else:
            state.variable_width = True
            state.width_contrast = _clamp_float(arg_clean, 0.05, 0.85, 0.4)
    elif cmd in ("s", "style"):
        state.style = default_state.style if not arg_clean else arg_clean.lower()
    elif cmd == "seed":
        if not arg_clean:
            state.seed = default_state.seed
        elif arg_clean.lower() in ("random", "-"):
            state.seed = None
        else:
            state.seed = _clamp_int(arg_clean, 0, 999999, state.seed)
    elif cmd in ("b", "bias", "legibility"):
        state.bias = (
            default_state.bias
            if not arg_clean
            else _clamp_float(arg_clean, 0.0, 2.5, state.bias)
        )
    elif cmd == "temp":
        state.temp = (
            default_state.temp
            if not arg_clean
            else _clamp_float(arg_clean, 0.05, 1.5, state.temp)
        )
    elif cmd == "scale":
        state.scale = 1.0 if not arg_clean else _clamp_float(arg_clean, 0.5, 2.2, 1.0)
    elif cmd == "indent":
        state.indent = 0.0 if not arg_clean else _clamp_float(arg_clean, -20.0, 260.0, 0.0)
    elif cmd == "align":
        al = (arg_clean or "left").lower()
        state.align = al if al in ("left", "center", "right") else "left"
    elif cmd == "prime":
        if not arg_clean or arg_clean.lower() in ("none", "off", "clear"):
            state.prime = None
        else:
            state.prime = arg_clean
    elif cmd == "reset":
        state.ink_color = default_state.ink_color
        state.stroke_width = default_state.stroke_width
        state.variable_width = default_state.variable_width
        state.width_contrast = default_state.width_contrast
        state.style = default_state.style
        state.seed = default_state.seed
        state.bias = default_state.bias
        state.temp = default_state.temp
        state.scale = default_state.scale
        state.indent = default_state.indent
        state.align = default_state.align
        state.prime = default_state.prime


def parse_markup(
    raw_text: str,
    *,
    default_style: str = "9",
    default_bias: float = 0.75,
    default_width: float = 1.25,
    default_ruled: bool = False,
    default_wrap_cols: int = 34,
) -> DocumentSpec:
    """Parse raw text with optional backslash escape codes into a DocumentSpec."""
    doc = DocumentSpec(
        ruled=default_ruled,
        margin_rule=default_ruled,
        wrap_cols=default_wrap_cols,
    )
    sticky = _State(
        ink_color="#111827",
        stroke_width=default_width,
        variable_width=False,
        width_contrast=0.4,
        style=default_style,
        seed=None,
        bias=default_bias,
        temp=0.35,
        scale=1.0,
        indent=0.0,
        align="left",
        prime=None,
    )
    ui_baseline = _State(
        ink_color="#111827",
        stroke_width=default_width,
        variable_width=False,
        width_contrast=0.4,
        style=default_style,
        seed=None,
        bias=default_bias,
        temp=0.35,
        scale=1.0,
        indent=0.0,
        align="left",
        prime=None,
    )
    explicit_colors: set[str] = set()

    # Expand unescaped '\n' escape sequences cleanly into line breaks (preserve '\\n')
    normalized_raw = raw_text.replace("\r\n", "\n")

    def _replace_nl(match: re.Match[str]) -> str:
        if match.group(1):
            doc.has_markup = True
            return "\n"
        return match.group(0)

    normalized_raw = re.sub(r"\\\\|(\\n)", _replace_nl, normalized_raw)

    raw_paragraphs = normalized_raw.split("\n")

    for raw_para in raw_paragraphs:
        if not raw_para.strip():
            continue

        tokens, para_has_markup = _tokenize_line(raw_para)
        if para_has_markup:
            doc.has_markup = True

        # Determine if line contains any visible text (vs directive-only / \br line)
        has_visible_text = any(kind == "text" and val.strip() != "" for kind, val, _ in tokens)
        has_br = any(kind == "cmd" and val == "br" for kind, val, _ in tokens)

        if has_br and not has_visible_text:
            doc.lines.append(LineSpec(text="", char_colors=[], is_blank=True))
            continue

        if not has_visible_text:
            # Directive-only configuration line: mutate sticky document & pen state
            for kind, val, arg in tokens:
                if kind == "cmd":
                    if val in ("c", "color"):
                        _apply_directive("ink", arg, doc, sticky, ui_baseline, explicit_colors)
                    else:
                        _apply_directive(val, arg, doc, sticky, ui_baseline, explicit_colors)
            continue

        # Content line: start from a copy of sticky state so local inline/line tweaks don't leak
        line_state = _State(**sticky.__dict__)
        cur_color = line_state.ink_color
        line_label: Optional[str] = None
        chars: list[str] = []
        char_cols: list[str] = []

        for kind, val, arg in tokens:
            if kind == "text":
                chars.append(val)
                char_cols.append(cur_color)
            elif kind == "cmd":
                if val == "_tab":
                    if not "".join(chars).strip():
                        line_state.indent = min(260.0, line_state.indent + 28.0)
                    else:
                        chars.append(" ")
                        char_cols.append(cur_color)
                elif val in ("c", "color"):
                    cur_color = (
                        resolve_color(arg, line_state.ink_color)
                        if (arg and arg.strip())
                        else line_state.ink_color
                    )
                elif val == "label":
                    line_label = arg.strip() if (arg and arg.strip()) else None
                elif val == "br":
                    pass
                else:
                    prev_ink = line_state.ink_color
                    _apply_directive(val, arg, doc, line_state, sticky, explicit_colors)
                    if line_state.ink_color != prev_ink:
                        cur_color = line_state.ink_color

        raw_visible = "".join(chars)
        clean_text, clean_cols = align_colors_to_clean_text(raw_visible, char_cols)
        if not clean_text:
            continue

        wrapped_chunks = _wrap_colored_chars(clean_text, clean_cols, doc.wrap_cols)
        for chunk_idx, (chunk_text, chunk_cols) in enumerate(wrapped_chunks):
            doc.lines.append(
                LineSpec(
                    text=chunk_text,
                    char_colors=chunk_cols,
                    ink_color=line_state.ink_color,
                    stroke_width=line_state.stroke_width,
                    variable_width=line_state.variable_width,
                    width_contrast=line_state.width_contrast,
                    style=line_state.style,
                    seed=line_state.seed,
                    bias=line_state.bias,
                    temp=line_state.temp,
                    scale=line_state.scale,
                    indent=line_state.indent,
                    align=line_state.align,
                    label=line_label if chunk_idx == 0 else None,
                    prime=line_state.prime,
                    is_blank=False,
                )
            )

    return doc


SYNTAX_REFERENCE: list[dict[str, str]] = [
    {"code": "\\c{crimson}...\\c{}", "desc": "Inline ink color (blue, forest, teal, navy, gold, or #hex)"},
    {"code": "\\w{2.2} / \\vwidth{0.45}", "desc": "Line stroke width or speed-based pen pressure"},
    {"code": "\\s{1..9} / \\seed{54}", "desc": "Override preset style or exact random seed per line"},
    {"code": "\\b{1.1} / \\temp{0.35}", "desc": "Legibility bias (0=unbiased) & sampling temperature"},
    {"code": "\\ruled / \\double_margin", "desc": "Enable ruled notebook paper or double margin rules"},
    {"code": "\\grid{20} / \\paper{cream}", "desc": "Graph grid spacing & paper theme (cream/aged/dark/mint/blueprint)"},
    {"code": "\\label{Q1.} / \\align{center}", "desc": "Printed header tag above line & left/center/right alignment"},
    {"code": "\\scale{1.3} / \\indent{24} / \\br", "desc": "Scale line height, horizontal indent, or blank spacer"},
    {"code": "\\prime{a01-000u}", "desc": "Condition on cached IAM-OnDB writer style (prime_0..5 / writer ID)"},
]
