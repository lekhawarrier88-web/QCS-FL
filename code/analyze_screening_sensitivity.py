"""Post-hoc analysis of existing matched summaries; no training or seed exclusion.
Run from any directory. Writes auditable CSVs in repository data/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sources = {
    "Random silo": ROOT / "data/matched_console_summaries.csv",
    "Largest silo": ROOT / "largest_silo/all_runs.csv",
}
methods = ["qcs_fl", "fltrust_adapted", "validation_topk"]
metrics = ["corrupt_norm_share", "corrupt_admission", "clean_rejection"]
contrasts, loo, conditionals, seed_rows = [], [], [], []
for scenario, path in sources.items():
    data = pd.read_csv(path)
    data = data[(data.noise == .8) & data.method.isin(methods)].copy()
    assert len(data) == (15 if scenario == "Random silo" else 18)
    assert data.groupby("seed").partition_hash.nunique().eq(1).all()
    assert data.groupby("seed").method.nunique().eq(3).all()
    assert not data.duplicated(["seed", "method"]).any()
    # Fixed four-out-of-five selectors: corrupted admission equals 4 x clean rejection.
    fixed = data[data.method.isin(["qcs_fl", "validation_topk"])]
    assert np.allclose(fixed.corrupt_admission, 4 * fixed.clean_rejection)
    q = data[data.method == "qcs_fl"].set_index("seed").sort_index()
    for method in methods:
        g = data[data.method == method].set_index("seed").sort_index()
        counts = (g.corrupt_admission * g.rounds).sum()
        assert np.isclose(counts, round(counts))
        # A rejected client has zero coefficient and magnitude share; sum over
        # rounds divided by counts is the conditional mean over admitted rounds.
        cond = (g.corrupt_norm_share * g.rounds).sum() / counts
        conditionals.append(dict(scenario=scenario, method=method,
            admitted=int(round(counts)), rounds=int(g.rounds.sum()),
            conditional_magnitude_pp=100*cond,
            mean_magnitude_pp=100*g.corrupt_norm_share.mean()))
        if method == "qcs_fl":
            continue
        assert g.index.equals(q.index)
        for metric in metrics:
            diff = 100*(q[metric] - g[metric])
            n = len(diff)
            half = t.ppf(.975, n-1)*diff.std(ddof=1)/np.sqrt(n)
            contrasts.append(dict(scenario=scenario, comparator=method,
                metric=metric, n=n, mean_pp=diff.mean(),
                low_pp=diff.mean()-half, high_pp=diff.mean()+half,
                lower=int((diff<0).sum()), equal=int((diff==0).sum()),
                higher=int((diff>0).sum())))
            for seed, v in diff.items():
                seed_rows.append(dict(scenario=scenario, comparator=method,
                    metric=metric, seed=seed, paired_diff_pp=v))
            for seed in q.index:
                qa, ba = q.drop(seed)[metric].mean(), g.drop(seed)[metric].mean()
                loo.append(dict(scenario=scenario, comparator=method,
                    metric=metric, omitted_seed=seed, qcs_mean_pp=100*qa,
                    comparator_mean_pp=100*ba, paired_diff_pp=100*(qa-ba),
                    reduction_percent=100*(1-qa/ba) if ba>0 else np.nan))
OUT=ROOT/"data"
for filename, rows in [
    ("screening_paired_intervals.csv", contrasts),
    ("screening_leave_one_seed_out.csv", loo),
    ("screening_conditional_magnitude.csv", conditionals),
    ("screening_per_seed_differences.csv", seed_rows),
]:
    pd.DataFrame(rows).to_csv(OUT/filename,index=False)
print(pd.DataFrame(contrasts).round(4).to_string(index=False))
print(pd.DataFrame(conditionals).round(4).to_string(index=False))
p = pd.DataFrame(loo)
print(p[(p.metric=="corrupt_norm_share")].groupby(["scenario","comparator"]).reduction_percent.agg(["min","max"]))
