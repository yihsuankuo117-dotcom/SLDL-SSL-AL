"""Tables and figures for the 2x2 (used by scripts/plot_results.py and the notebook)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data as D

CELLS = [("supervised", "random"), ("supervised", "entropy"),
         ("fixmatch", "random"), ("fixmatch", "entropy")]
CELL_ID = {c: i + 1 for i, c in enumerate(CELLS)}                 # (1) .. (4), as in the README
TRAIN_NAME = {"supervised": "Supervised", "fixmatch": "FixMatch"}
QUERY_NAME = {"random": "Random", "entropy": "Entropy", "least_confidence": "Least confidence",
              "margin": "Margin"}
COLORS = {"supervised": "#4C72B0", "fixmatch": "#DD8452"}
STYLES = {"random": dict(ls="--", marker="o", mfc="white"), "entropy": dict(ls="-", marker="s")}

# Reference numbers (WRN-28-2, CIFAR-10). Paper values: FixMatch (RA), Sohn et al. 2020, Table 2,
# 5 folds, 2**20 steps -- check against the paper before quoting them in the report.
PAPER = pd.DataFrame([
    dict(source="FixMatch paper (2^20 steps, 5 folds)", method="FixMatch", n_labels=40, acc=86.19, std=3.37),
    dict(source="FixMatch paper (2^20 steps, 5 folds)", method="FixMatch", n_labels=250, acc=94.93, std=0.65),
    dict(source="FixMatch paper (2^20 steps, 5 folds)", method="FixMatch", n_labels=4000, acc=95.74, std=0.05),
    dict(source="Demo 1 (2^16 steps, seed 0)", method="Supervised", n_labels=250, acc=43.73, std=np.nan),
    dict(source="Demo 1 (2^16 steps, seed 0)", method="FixMatch", n_labels=250, acc=90.20, std=np.nan),
])


def to_markdown(df, index=True):
    """DataFrame -> GitHub markdown table (no extra dependency such as tabulate)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    fmt = lambda v: "" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def cell_name(train, query):
    return f"({CELL_ID.get((train, query), '?')}) {TRAIN_NAME.get(train, train)} + {QUERY_NAME.get(query, query)}"


def summary(df):
    """Mean / std / number of seeds of test accuracy (%) per cell and budget."""
    g = df.groupby(["train", "query", "n_labels"]).test_acc
    out = pd.concat([g.mean() * 100, g.std() * 100, g.count()], axis=1)
    out.columns = ["acc", "std", "seeds"]
    return out.reset_index()


def table_2x2(df, n_labels):
    """The 2x2 table at one budget: rows = train, columns = query, cells = mean acc (+- std)."""
    s = summary(df)
    s = s[s.n_labels == n_labels]
    fmt = lambda r: f"{r.acc:.2f}" + (f" ± {r['std']:.2f}" if r.seeds > 1 else "")
    t = s.assign(v=s.apply(fmt, axis=1)).pivot(index="train", columns="query", values="v")
    t = t.reindex(index=[i for i in ["supervised", "fixmatch"] if i in t.index],
                  columns=[c for c in ["random", "entropy"] if c in t.columns])
    t.index = [TRAIN_NAME[i] for i in t.index]
    t.columns = [QUERY_NAME[c] for c in t.columns]
    t.index.name, t.columns.name = "train \\ query", None
    return t


def table_all(df):
    """Every cell x every budget, mean acc (%)."""
    s = summary(df)
    s["cell"] = [cell_name(t, q) for t, q in zip(s.train, s["query"])]
    t = s.pivot(index="cell", columns="n_labels", values="acc").round(2)
    t.columns = [f"{c:,} labels" for c in t.columns]
    return t.sort_index()


def plot_curves(df, full_acc=None, ax=None, title="Test accuracy vs. number of labels"):
    ax = ax or plt.gca()
    s = summary(df)
    for train, query in CELLS:
        g = s[(s.train == train) & (s["query"] == query)]
        if g.empty:
            continue
        ax.plot(g.n_labels, g.acc, color=COLORS[train], label=cell_name(train, query), **STYLES[query])
        if (g.seeds > 1).any():
            ax.fill_between(g.n_labels, g.acc - g["std"], g.acc + g["std"], color=COLORS[train], alpha=0.15)
    if full_acc is not None:
        ax.axhline(full_acc * 100, ls=":", c="k", lw=1)
        ax.text(s.n_labels.max(), full_acc * 100, f"all labels (supervised): {full_acc:.1%} ",
                va="bottom", ha="right", fontsize=8)
    ax.set_xscale("log", base=2)
    ns = sorted(s.n_labels.unique())
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n:,}" for n in ns])
    ax.set_xlabel("number of labeled images")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def paired_gain(df, a, b):
    """Mean +- std over seeds of acc(a) - acc(b) in percentage points, paired by (seed, n_labels).
    a, b are (train, query) tuples."""
    key = ["seed", "n_labels"]
    da = df[(df.train == a[0]) & (df["query"] == a[1])].set_index(key).test_acc
    db = df[(df.train == b[0]) & (df["query"] == b[1])].set_index(key).test_acc
    d = ((da - db).dropna() * 100).groupby("n_labels").agg(["mean", "std", "count"])
    return d


def plot_gains(df, axes=None):
    """Left: what active learning adds (entropy - random) for each train method.
    Right: what semi-supervised learning adds (FixMatch - supervised) for each query strategy."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 4))
    for train in ["supervised", "fixmatch"]:
        d = paired_gain(df, (train, "entropy"), (train, "random"))
        if len(d):
            axes[0].errorbar(d.index, d["mean"], yerr=d["std"].fillna(0), color=COLORS[train],
                             marker="o", capsize=3, label=f"{TRAIN_NAME[train]}: entropy − random")
    for query, c in [("random", "#555555"), ("entropy", "#2CA02C")]:
        d = paired_gain(df, ("fixmatch", query), ("supervised", query))
        if len(d):
            axes[1].errorbar(d.index, d["mean"], yerr=d["std"].fillna(0), color=c, marker="o",
                             capsize=3, label=f"{QUERY_NAME[query]}: FixMatch − supervised")
    for ax, t in zip(axes, ["Gain from active learning", "Gain from semi-supervised learning"]):
        ax.axhline(0, c="k", lw=0.8)
        ax.set_xscale("log", base=2)
        ns = sorted(df.n_labels.unique())
        ax.set_xticks(ns)
        ax.set_xticklabels([f"{n:,}" for n in ns])
        ax.set_xlabel("number of labeled images")
        ax.set_ylabel("accuracy difference (percentage points)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    return axes


def load_queries(results_dir, train, query, seed=0):
    """Class counts and model error rate of the images picked in every round of one cell."""
    f = Path(results_dir) / f"{train}_{query}_seed{seed}" / "queries.jsonl"
    if not f.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in f.read_text().splitlines() if line.strip()])


def plot_query_classes(results_dir, seed=0, axes=None, max_labels=None):
    """Class distribution of all images bought after round 0, one panel per cell.

    max_labels: only count images bought up to this budget, so cells with longer runs stay comparable."""
    if axes is None:
        _, axes = plt.subplots(1, 4, figsize=(16, 3.2), sharey=True)
    for ax, (train, query) in zip(np.ravel(axes), CELLS):
        q = load_queries(results_dir, train, query, seed)
        if max_labels is not None and len(q):
            q = q[q.n_before + q.k <= max_labels]
        ax.set_title(cell_name(train, query), fontsize=9)
        if q.empty:
            ax.text(0.5, 0.5, "no results yet", ha="center", transform=ax.transAxes)
            continue
        counts = np.sum(np.stack(q.picked_class_counts.values), axis=0)
        ax.bar(range(D.NUM_CLASSES), counts, color=COLORS[train], alpha=0.85 if query == "entropy" else 0.5)
        ax.axhline(counts.sum() / D.NUM_CLASSES, c="k", ls=":", lw=1)
        ax.set_xticks(range(D.NUM_CLASSES))
        ax.set_xticklabels(D.CLASSES, rotation=60, fontsize=7)
    np.ravel(axes)[0].set_ylabel("images bought")
    return axes
