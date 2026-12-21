"""Run one cell of the 2x2 (one train method x one query strategy x one seed).

    python scripts/run_cell.py --train fixmatch   --query entropy --seed 0
    python scripts/run_cell.py --train supervised --query random  --seed 0
    python scripts/run_cell.py --full-label --seed 0          # upper bound: all 50,000 labels

    # 1-minute code check on random data (no download, CPU is fine):
    python scripts/run_cell.py --train fixmatch --query entropy --synthetic \
        --budgets 20 40 80 --iters 20 --eval-every 10 --log-every 10 --workers 0 --out results_synthetic

Finished rounds are skipped and an interrupted round resumes, so re-running the same command is safe.
"""
import argparse
import sys
from dataclasses import fields
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from ssl_al.al_loop import DEFAULT_BUDGETS, run_cell, run_full_label  # noqa: E402
from ssl_al.strategies import STRATEGIES  # noqa: E402
from ssl_al.trainer import TRAIN_METHODS, TrainConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", choices=TRAIN_METHODS)
    ap.add_argument("--query", choices=list(STRATEGIES))
    ap.add_argument("--full-label", action="store_true", help="supervised on all labels (upper bound)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    ap.add_argument("--init", choices=["balanced", "random"], default="balanced")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=None, help="results folder (default: results/)")
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        if f.name == "method":
            continue
        d = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if isinstance(d, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=d)
        else:
            ap.add_argument(flag, type=type(d), default=d)
    a = ap.parse_args()
    cfg = TrainConfig(**{f.name: getattr(a, f.name) for f in fields(TrainConfig) if f.name != "method"})
    out = a.out or str(HERE / ("results_synthetic" if a.synthetic else "results"))
    if a.full_label:
        run_full_label(seed=a.seed, train_cfg=cfg, results_dir=out, synthetic=a.synthetic)
        return
    if not (a.train and a.query):
        ap.error("--train and --query are required (or use --full-label)")
    curve = run_cell(a.train, a.query, seed=a.seed, budgets=a.budgets, init=a.init, train_cfg=cfg,
                     results_dir=out, synthetic=a.synthetic)
    print(curve.to_string(index=False))


if __name__ == "__main__":
    main()
