"""Collect every finished round and write figures + a markdown summary.

    python scripts/plot_results.py                       # reads results/
    python scripts/plot_results.py --results results_synthetic

Outputs: <results>/figures/learning_curves.png, gains.png, query_classes.png, summary.md
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from ssl_al import plots as P  # noqa: E402
from ssl_al.al_loop import collect_results  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--seed", type=int, default=0, help="seed used for the query-class figure")
    a = ap.parse_args()
    res = Path(a.results)
    df = collect_results(res)
    if df.empty:
        print(f"no finished rounds in {res}")
        return
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    full = res / f"supervised_full_seed0" / "final.json"
    full_acc = json.loads(full.read_text())["test_acc"] if full.exists() else None

    fig, ax = plt.subplots(figsize=(8, 5))
    P.plot_curves(df, full_acc, ax=ax)
    fig.tight_layout(); fig.savefig(fig_dir / "learning_curves.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    P.plot_gains(df, axes)
    fig.tight_layout(); fig.savefig(fig_dir / "gains.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2), sharey=True)
    P.plot_query_classes(res, a.seed, axes, max_labels=2000)
    fig.tight_layout(); fig.savefig(fig_dir / "query_classes.png", dpi=150); plt.close(fig)

    df.to_csv(res / "all_rounds.csv", index=False)
    lines = ["# SSL × AL on CIFAR-10: results", "",
             f"seeds: {sorted(df.seed.unique().tolist())}", "",
             "## Test accuracy (%) of every cell", "", P.to_markdown(P.table_all(df)), ""]
    for n in sorted(df.n_labels.unique()):
        lines += [f"## 2×2 at {n:,} labels", "", P.to_markdown(P.table_2x2(df, n)), ""]
    if full_acc is not None:
        lines += [f"Supervised with all 50,000 labels: **{full_acc:.2%}**", ""]
    lines += ["## Reference numbers", "", P.to_markdown(P.PAPER, index=False), ""]
    (fig_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"saved figures and summary to {fig_dir}")


if __name__ == "__main__":
    main()
