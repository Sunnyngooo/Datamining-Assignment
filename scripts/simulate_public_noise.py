"""Simulate how noisy a 298-paper Public score is, and how far swapping a few boundary papers moves it.

Uses the out-of-fold predictions of the first SPECTER2 model (experiments/specter2_first_runs/results/specter2_oof.csv),
restricted to the four venues present in the test set. Only the size of the noise matters here,
not the absolute score of that older model.

Usage:
    python scripts/simulate_public_noise.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_VENUE_COUNTS = {"cav": 221, "lics": 187, "kr": 151, "lpnmr": 37}   # số bài mỗi venue trong Test.csv
N_SELECT, N_ITER, SEED = 358, 3000, 0


def score(priority: np.ndarray, label: np.ndarray) -> float:
    sel = priority > 0
    if sel.sum() == 0:
        return 0.0
    order = np.argsort(-priority[sel], kind="stable")
    gain = (label[sel][order] - 1) / 4
    w = 1 / np.log2(np.arange(2, len(gain) + 2))
    q = (w * gain).sum() / w.sum()
    r = (label[sel] > 1).sum() / max((label > 1).sum(), 1)
    return 2 * q * r / (q + r) if q + r else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", type=Path, default=PROJECT_ROOT / "experiments/specter2_first_runs/results/specter2_oof.csv")
    args = ap.parse_args()

    oof = pd.read_csv(args.oof)
    oof = oof[oof["venue"].isin(TEST_VENUE_COUNTS)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    s = oof["priority_score"].to_numpy(float) + rng.uniform(0, 1e-6, len(oof))   # phá hòa điểm
    y = oof["Label"].to_numpy()
    venues = oof["venue"].to_numpy()

    public_scores, deltas = [], {m: [] for m in (2, 6, 10)}
    for _ in range(N_ITER):
        idx = np.concatenate([rng.choice(np.flatnonzero(venues == v), n, replace=True)
                              for v, n in TEST_VENUE_COUNTS.items()])
        ss, yy = s[idx], y[idx]
        thr = np.sort(ss)[-N_SELECT]
        pr = np.where(ss >= thr, ss, 0)
        half = rng.permutation(len(idx))[: len(idx) // 2]          # một nửa ngẫu nhiên = "Public"
        base = score(pr[half], yy[half])
        public_scores.append(base)
        sel, uns = np.flatnonzero(pr > 0), np.flatnonzero(pr == 0)
        for m in deltas:
            # đổi m bài sát ngưỡng: bỏ m bài thấp nhất trong danh sách, thêm m bài cao nhất ngoài danh sách
            lo = sel[np.argsort(ss[sel])[: 3 * m]]
            hi = uns[np.argsort(-ss[uns])[: 3 * m]]
            out, inn = rng.choice(lo, m, replace=False), rng.choice(hi, m, replace=False)
            p2 = pr.copy()
            p2[out] = 0
            p2[inn] = thr * 1.0001 - 1e-9 * rng.random(m)
            deltas[m].append(score(p2[half], yy[half]) - base)

    a = np.array(public_scores)
    print(f"Public-like score: mean {a.mean():.4f}  SD {a.std():.4f}  "
          f"90% range {np.percentile(a, 5):.4f}-{np.percentile(a, 95):.4f}")
    for m, v in deltas.items():
        v = np.array(v)
        print(f"swap {m:2d} boundary papers: SD of Public delta {v.std():.4f}; "
              f"P(|delta|>=0.002) {np.mean(np.abs(v) >= 0.002):.2f}; P(|delta|>=0.004) {np.mean(np.abs(v) >= 0.004):.2f}")


if __name__ == "__main__":
    main()
