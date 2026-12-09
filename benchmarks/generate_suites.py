"""Deterministically generate Suite 3 (High-Density & Tall-Stack Stress-Test) instances."""

from __future__ import annotations

from pathlib import Path
import numpy as np


CONFIGS = [
    ("R041610_0544", 4, 16, 10, 544),
    ("R061610_0816", 6, 16, 10, 816),
    ("R101608_1152", 10, 16, 8, 1152),
    ("R201608_2176", 20, 16, 8, 2176),
]


def generate_instance(rng: np.random.Generator, n_bays: int, n_rows: int, n_tiers: int, n_containers: int) -> np.ndarray:
    n_stacks = n_bays * n_rows
    assert n_containers <= n_stacks * n_tiers - (n_tiers - 1)
    perm = rng.permutation(n_containers) + 1
    stacks: list[list[int]] = [[] for _ in range(n_stacks)]
    avail = list(range(n_stacks))
    for cid in perm:
        pick = int(rng.integers(0, len(avail)))
        s = avail[pick]
        stacks[s].append(int(cid))
        if len(stacks[s]) >= n_tiers:
            avail[pick] = avail[-1]
            avail.pop()
    yard = np.zeros((n_bays, n_rows, n_tiers), dtype=np.int32)
    for s_idx, col in enumerate(stacks):
        b = s_idx // n_rows
        r = s_idx % n_rows
        for t_idx, cid in enumerate(col):
            yard[b, r, t_idx] = cid
    return yard


def write_crp_txt(path: Path, name: str, yard: np.ndarray, n_containers: int) -> None:
    n_bays, n_rows, _ = yard.shape
    lines = [f"{name} {n_bays} {n_rows} {yard.shape[2]} {n_containers} {n_containers}"]
    for b in range(n_bays):
        for r in range(n_rows):
            col = [int(v) for v in yard[b, r] if v > 0]
            if not col:
                continue
            pairs = " ".join(f"{v:4d} {v:4d}" for v in col)
            lines.append(f"{b + 1:2d} {r + 1:2d} {len(col):2d} {pairs}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "benchmarks" / "stress_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    count = 0
    for prefix, b, r, t, n in CONFIGS:
        for idx in range(1, 21):
            name = f"{prefix}_{idx:03d}"
            yard = generate_instance(rng, b, r, t, n)
            write_crp_txt(out_dir / f"{name}.txt", name, yard, n)
            count += 1
    print(f"Generated {count} stress-test instances in {out_dir}")


if __name__ == "__main__":
    main()
