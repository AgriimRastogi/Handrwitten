"""Extract 6 distinct real IAM writer style primes into Handrwitten/datas/styles/."""

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "Handrwitten"))

from hws.iam import iter_raw_lines

IAM_ROOT = REPO_ROOT / "Handrwitten" / "datas" / "raw" / "iam-ondb"
OUT_DIR = REPO_ROOT / "Handrwitten" / "datas" / "styles"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    seen_writers = set()
    primes = []
    arrays = {}

    for line in iter_raw_lines(
        IAM_ROOT / "ascii",
        IAM_ROOT / "lineStrokes",
        IAM_ROOT / "original",
    ):
        wid = line.writer_id or line.form_id
        txt = line.text.strip()
        # Pick clean, medium-length priming lines (18-32 chars, no weird symbols)
        if wid in seen_writers:
            continue
        if not (18 <= len(txt) <= 32):
            continue
        if not all(ch.isalnum() or ch in " .,;'-" for ch in txt):
            continue
        if len(line.points) < 120 or len(line.points) > 650:
            continue

        idx = len(primes)
        key = f"prime_{idx}"
        arrays[key] = line.points.astype(np.float32)
        primes.append({
            "key": key,
            "writer_id": wid,
            "form_id": line.form_id,
            "text": txt,
            "num_points": int(len(line.points)),
        })
        seen_writers.add(wid)
        print(f"[{idx+1}/6] writer={wid} form={line.form_id} pts={len(line.points)} text={txt!r}")
        if len(primes) >= 6:
            break

    np.savez(OUT_DIR / "iam_primes.npz", **arrays)
    (OUT_DIR / "iam_primes.json").write_text(json.dumps(primes, indent=2), encoding="utf-8")
    print(f"Saved {len(primes)} primes to {OUT_DIR}")


if __name__ == "__main__":
    main()
