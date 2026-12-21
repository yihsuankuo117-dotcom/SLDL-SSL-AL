"""The active learning loop that runs one cell of the 2x2.

                     | query = random | query = entropy (uncertainty)
    -----------------+----------------+-----------------------------
    train=supervised |       (1)      |              (2)
    train=fixmatch   |       (3)      |              (4)

One cell = one (train, query, seed). With budgets 250 -> 500 -> 1000 -> 2000:

    round 0: initial labeled set (250)  -> train -> evaluate -> query 250 more
    round 1: 500 labels                 -> train -> evaluate -> query 500 more
    round 2: 1,000 labels               -> train -> evaluate -> query 1,000 more
    round 3: 2,000 labels               -> train -> evaluate

Every round trains a fresh WRN-28-2 from scratch. The "oracle" is simulated: all CIFAR-10 labels
are known, they are only revealed for images that have been queried.

Round 0 does not depend on the query strategy (same initial labels, same training), so it is
trained once per (train, seed) in results/<train>_init_seed<seed>_n<N>/ and shared by both cells.

Layout of results/:
    <train>_init_seed<s>_n<N0>/                 round 0, shared by random and entropy
    <train>_<query>_seed<s>/round<r>_n<N>/      rounds 1, 2, 3
        final.json        test accuracy, class counts of the labeled set and of the new picks
        predictions.npz   EMA model's probabilities on test and on all 50,000 train images
        eval_log.csv, train_log.csv
        last.pt, model_ema.pt                   (weights, not in git)
    <train>_<query>_seed<s>/curve.csv           one row per round (n_labels, test_acc)

Every finished round is skipped when the command is run again, and an interrupted round resumes
from its last.pt, so `run_all.sh` can simply be restarted after a disconnect.
"""
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .strategies import STRATEGIES, uncertainty_score
from .trainer import TrainConfig, train_round

DEFAULT_BUDGETS = (250, 500, 1000, 2000)


def _class_counts(y, idx):
    return np.bincount(y[idx], minlength=D.NUM_CLASSES).tolist()


def _train_or_load(cfg, data, labeled_idx, out, seed, meta):
    """Train one round unless out/final.json already exists. Returns (final dict, train_probs)."""
    final_path = out / "final.json"
    if final_path.exists():
        final = json.loads(final_path.read_text())
        if final.get("labeled_idx_hash") == _hash(labeled_idx):
            train_probs = np.load(out / "predictions.npz")["train_probs"].astype(np.float32)
            print(f"  [skip] {out.name}: already done, test acc {final['test_acc']:.2%}", flush=True)
            return final, train_probs
        raise RuntimeError(f"{out} was trained on a different labeled set; delete it to retrain.")
    t = time.time()
    res = train_round(cfg, data, labeled_idx, out, seed=seed)
    y_tr = data[1]
    final = dict(meta, n_labels=int(len(labeled_idx)), test_acc=res["test_acc"],
                 labeled_class_counts=_class_counts(y_tr, labeled_idx),
                 labeled_idx_hash=_hash(labeled_idx), train_minutes=round((time.time() - t) / 60, 1),
                 train_config=asdict(cfg))
    final_path.write_text(json.dumps(final, indent=2))
    (out / "last.pt").unlink(missing_ok=True)           # keep model_ema.pt, drop optimizer state
    print(f"  [done] {out.name}: test acc {res['test_acc']:.2%} ({final['train_minutes']} min)",
          flush=True)
    # query from the same float16 probabilities that are saved, so a resumed run picks the same images
    return final, res["train_probs"].astype(np.float16).astype(np.float32)


def _hash(idx):
    return hashlib.sha1(np.sort(np.asarray(idx)).astype(np.int64).tobytes()).hexdigest()[:16]


def run_cell(train_method, query, seed=0, budgets=DEFAULT_BUDGETS, init="balanced",
             train_cfg: TrainConfig = None, results_dir="results", synthetic=False):
    """Run one cell of the 2x2 for one seed. Returns its learning curve as a DataFrame."""
    assert query in STRATEGIES, query
    budgets = sorted(int(b) for b in budgets)
    cfg = replace(train_cfg or TrainConfig(), method=train_method)
    results_dir = Path(results_dir)
    cell = results_dir / f"{train_method}_{query}_seed{seed}"
    cell.mkdir(parents=True, exist_ok=True)
    (cell / "config.json").write_text(json.dumps(dict(train=train_method, query=query, seed=seed,
                                                      budgets=budgets, init=init, synthetic=synthetic,
                                                      train_config=asdict(cfg)), indent=2))
    print(f"=== cell train={train_method} query={query} seed={seed} budgets={budgets} ===", flush=True)

    data = D.load_cifar10(synthetic=synthetic)
    x_tr, y_tr, x_te, y_te = data
    labeled = D.initial_labeled_set(y_tr, budgets[0], seed=seed, mode=init)
    rng = np.random.default_rng(seed + 1000)          # query RNG (only random sampling uses it)
    meta = dict(train=train_method, query=query, seed=seed, init=init)

    rows, queried = [], []
    for r, n in enumerate(budgets):
        assert len(labeled) == n, (len(labeled), n)
        if r == 0:
            out = results_dir / f"{train_method}_init_seed{seed}_n{n}"
            final, probs = _train_or_load(cfg, data, labeled, out, seed,
                                          dict(meta, query="(shared)", round=0))
        else:
            out = cell / f"round{r}_n{n}"
            final, probs = _train_or_load(cfg, data, labeled, out, seed, dict(meta, round=r))
        rows.append(dict(train=train_method, query=query, seed=seed, round=r, n_labels=n,
                         test_acc=final["test_acc"]))
        pd.DataFrame(rows).to_csv(cell / "curve.csv", index=False)
        if r == len(budgets) - 1:
            break

        # ---- query: pick budgets[r+1] - n new images from the unlabeled pool ----
        k = budgets[r + 1] - n
        pool = np.setdiff1d(np.arange(len(y_tr)), labeled)
        p_pool = probs[pool]
        pick = pool[STRATEGIES[query](p_pool, k, rng)]
        queried.append(pick)
        info = dict(round=r, n_before=n, k=k, picked_class_counts=_class_counts(y_tr, pick),
                    picked_wrong_rate=float((probs[pick].argmax(1) != y_tr[pick]).mean()),
                    pool_wrong_rate=float((p_pool.argmax(1) != y_tr[pool]).mean()),
                    picked_mean_entropy=float(uncertainty_score(probs[pick]).mean()),
                    pool_mean_entropy=float(uncertainty_score(p_pool).mean()))
        with open(cell / "queries.jsonl", "a" if r else "w") as f:
            f.write(json.dumps(info) + "\n")
        labeled = np.sort(np.concatenate([labeled, pick]))   # the oracle reveals these labels

    np.savez_compressed(cell / "queried.npz", initial=D.initial_labeled_set(y_tr, budgets[0], seed, init),
                        **{f"round{r}": q for r, q in enumerate(queried)})
    return pd.DataFrame(rows)


def run_full_label(seed=0, train_cfg: TrainConfig = None, results_dir="results", synthetic=False):
    """Upper bound: supervised WRN-28-2 trained once on all training labels."""
    cfg = replace(train_cfg or TrainConfig(), method="supervised")
    data = D.load_cifar10(synthetic=synthetic)
    all_idx = np.arange(len(data[1]))
    out = Path(results_dir) / f"supervised_full_seed{seed}"
    final, _ = _train_or_load(cfg, data, all_idx, out, seed,
                              dict(train="supervised", query="(all labels)", seed=seed, round=0))
    return final


def collect_results(results_dir="results"):
    """All finished rounds as one DataFrame (train, query, seed, round, n_labels, test_acc).

    Round 0 (shared) is duplicated into both query strategies so every curve starts at 250.
    """
    results_dir = Path(results_dir)
    rows = []
    for cfg_path in sorted(results_dir.glob("*_seed*/config.json")):
        cell = json.loads(cfg_path.read_text())
        if "query" not in cell:
            continue
        b0 = cell["budgets"][0]
        init_dir = results_dir / f"{cell['train']}_init_seed{cell['seed']}_n{b0}"
        dirs = [(0, init_dir)] + [(int(d.name.split("_")[0][5:]), d)
                                  for d in cfg_path.parent.glob("round*_n*")]
        for r, d in dirs:
            f = d / "final.json"
            if f.exists():
                fin = json.loads(f.read_text())
                rows.append(dict(train=cell["train"], query=cell["query"], seed=cell["seed"],
                                 round=r, n_labels=fin["n_labels"], test_acc=fin["test_acc"]))
    df = pd.DataFrame(rows, columns=["train", "query", "seed", "round", "n_labels", "test_acc"])
    return df.sort_values(["train", "query", "seed", "n_labels"]).reset_index(drop=True)

