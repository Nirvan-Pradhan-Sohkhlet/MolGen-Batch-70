"""Combine several runs of experiments/run_experiment.py (different --seed) into one table with
mean, standard deviation and a 95% confidence interval, and optionally compare two sets of runs.

    # one configuration, several seeds
    python experiments/aggregate_seeds.py runs/esm150M_seed0 runs/esm150M_seed1 runs/esm150M_seed2 \\
        --out results/esm150M

    # compare two configurations on the SAME seeds (paired by the seed stored in run_config.json)
    python experiments/aggregate_seeds.py runs/esm150M_seed* --vs runs/scratch_seed* --out results/esm_vs_scratch

Each --seed changes the train/held-out protein split as well as the training randomness, so the
spread includes how much the result depends on WHICH proteins are held out. With only 3 seeds the
confidence interval is wide (t-distribution, 2 degrees of freedom): report it, do not hide it.
A difference is only worth claiming if its interval excludes 0 and it has the same sign in every seed.
"""
import argparse
import glob
import json
import math
import os

import pandas as pd

# two-sided 95% critical values of Student's t, by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}

KEY_METRICS = ["validity", "uniqueness", "novelty", "drug_like", "mean_qed",
               "own_tanimoto", "wrong_tanimoto", "empty_tanimoto", "neighbor_tanimoto", "random_tanimoto",
               "own_minus_wrong", "own_minus_empty", "own_minus_neighbor",
               "cond_gap_heldout", "cond_gap_train"]


def t_crit(df: int) -> float:
    if df < 1:
        return float("nan")
    keys = [k for k in T95 if k <= df]
    return T95[max(keys)] if df < 30 else 1.96


def load_runs(patterns):
    rows = []
    for pat in patterns:
        for d in sorted(glob.glob(pat)):
            path = os.path.join(d, "eval_summary.json")
            if not os.path.exists(path):
                print(f"skipping {d}: no eval_summary.json (run not finished?)")
                continue
            with open(path) as fh:
                summ = json.load(fh)
            cfg_path = os.path.join(d, "run_config.json")
            summ["seed"] = None
            if os.path.exists(cfg_path):
                with open(cfg_path) as fh:
                    summ["seed"] = json.load(fh).get("seed")
            summ["run"] = d
            rows.append(summ)
    if not rows:
        raise SystemExit("no finished runs found")
    return pd.DataFrame(rows)


def describe(df: pd.DataFrame, metrics):
    out = []
    n = len(df)
    for m in metrics:
        if m not in df.columns or df[m].isna().all():
            continue
        v = df[m].astype(float)
        sd = float(v.std(ddof=1)) if n > 1 else float("nan")
        half = t_crit(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
        out.append(dict(metric=m, n_runs=n, mean=round(float(v.mean()), 4), sd=round(sd, 4),
                        ci95_low=round(float(v.mean()) - half, 4), ci95_high=round(float(v.mean()) + half, 4)))
    return pd.DataFrame(out)


def compare(a: pd.DataFrame, b: pd.DataFrame, metrics):
    merged = a.merge(b, on="seed", suffixes=("_a", "_b"))
    if merged.empty:
        raise SystemExit("no seeds in common between the two sets of runs")
    out = []
    n = len(merged)
    for m in metrics:
        if f"{m}_a" not in merged or merged[f"{m}_a"].isna().all() or merged[f"{m}_b"].isna().all():
            continue
        d = (merged[f"{m}_a"] - merged[f"{m}_b"]).astype(float)
        sd = float(d.std(ddof=1)) if n > 1 else float("nan")
        half = t_crit(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
        out.append(dict(metric=m, n_seeds=n, mean_diff_a_minus_b=round(float(d.mean()), 4),
                        ci95_low=round(float(d.mean()) - half, 4), ci95_high=round(float(d.mean()) + half, 4),
                        seeds_a_greater=int((d > 0).sum()),
                        excludes_zero=bool(n > 1 and (d.mean() - half > 0 or d.mean() + half < 0))))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories or glob patterns (each has eval_summary.json)")
    ap.add_argument("--vs", nargs="+", help="a second set of runs to compare against, paired by seed")
    ap.add_argument("--out", help="write <out>.csv and <out>.md")
    ap.add_argument("--metrics", nargs="+", default=KEY_METRICS)
    args = ap.parse_args()

    a = load_runs(args.runs)
    table = describe(a, args.metrics)
    title = f"{len(a)} runs, seeds {sorted(a['seed'].dropna().astype(int).tolist())}"
    if args.vs:
        b = load_runs(args.vs)
        table = compare(a, b, args.metrics)
        title = f"paired comparison A - B over seeds in common ({len(a)} runs vs {len(b)} runs)"
    print(title)
    print(table.to_string(index=False))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        table.to_csv(args.out + ".csv", index=False)
        with open(args.out + ".md", "w") as fh:
            fh.write(f"{title}\n\n{table.to_markdown(index=False)}\n")
        print(f"wrote {args.out}.csv and {args.out}.md")


if __name__ == "__main__":
    main()
