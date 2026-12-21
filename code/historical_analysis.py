#!/usr/bin/env python3
"""
Aggregate QCS-FL Option-B results into manuscript tables and figures.

Usage:
    python analyze_results.py --results /content/drive/MyDrive/QCS_FL_OptionB \
                              --out /content/drive/MyDrive/QCS_FL_OptionB/analysis

Reads every <dataset>/<tag>/seed_<k>/summary.json, round_metrics.csv and
client_round_metrics.csv. Writes CSV + LaTeX (booktabs) tables and PDF/PNG figures.
All predictive numbers are TEST metrics of the validation-selected checkpoint,
reported as mean +/- sample std over seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None

DATASETS = ["pathmnist", "bloodmnist", "organamnist"]
DNAME = {"pathmnist": "PathMNIST", "bloodmnist": "BloodMNIST", "organamnist": "OrganAMNIST"}
MAIN = ["fedavg", "fedprox", "fednova", "scaffold", "qcs_fl"]
MNAME = {"fedavg": "FedAvg", "fedprox": "FedProx", "fednova": "FedNova",
         "scaffold": "SCAFFOLD", "qcs_fl": "QCS-FL", "qcs_fl__random_select": "Random selection"}
MAIN_ROWS = MAIN + ["qcs_fl__random_select"]   # control row shown when available
ABL = ["qcs_fl", "qcs_fl__no_utility", "qcs_fl__no_reliability", "qcs_fl__no_diversity",
       "qcs_fl__no_smoothing", "qcs_fl__no_fairness", "qcs_fl__no_exploration",
       "qcs_fl__topk", "qcs_fl__size_agg", "qcs_fl__random_select"]
ANAME = {"qcs_fl": "Full QCS-FL", "qcs_fl__no_utility": "w/o utility",
         "qcs_fl__no_reliability": "w/o reliability", "qcs_fl__no_diversity": "w/o diversity",
         "qcs_fl__no_smoothing": "w/o reward smoothing", "qcs_fl__no_fairness": "w/o participation comp.",
         "qcs_fl__no_exploration": "w/o exploration", "qcs_fl__topk": "Deterministic Top-$K$",
         "qcs_fl__size_agg": "Size-only aggregation", "qcs_fl__random_select": "Random selection (control)"}
METRICS = [("test_acc", "Accuracy"), ("test_macro_f1", "Macro-F1"),
           ("test_weighted_f1", "Weighted-F1"), ("test_loss", "Loss")]


def load(results):
    rows, rounds, clients = [], [], []
    for sj in Path(results).glob("*/*/seed_*/summary.json"):
        s = json.loads(sj.read_text())
        rows.append(s)
        rm = pd.read_csv(sj.parent / "round_metrics.csv")
        rm["dataset"], rm["tag"], rm["seed"] = s["dataset"], s["tag"], s["seed"]
        rounds.append(rm)
        cm = pd.read_csv(sj.parent / "client_round_metrics.csv")
        cm["dataset"], cm["tag"], cm["seed"] = s["dataset"], s["tag"], s["seed"]
        clients.append(cm)
    if not rows:
        raise SystemExit(f"No summary.json files under {results}")
    return (pd.DataFrame(rows), pd.concat(rounds, ignore_index=True),
            pd.concat(clients, ignore_index=True))


def ms(x, d=4):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "--"
    if len(x) == 1:
        return f"{x.iloc[0]:.{d}f}"
    return f"{x.mean():.{d}f} $\\pm$ {x.std(ddof=1):.{d}f}"


def latex_table(df, caption, label, colfmt=None, notes=None, fit=False):
    colfmt = colfmt or "l" * len(df.columns)
    lines = ["\\begin{table*}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\small", ("\\resizebox{\\textwidth}{!}{%" if fit else ""),
             f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule",
             " & ".join(f"\\textbf{{{c}}}" for c in df.columns) + " \\\\", "\\midrule"]
    prev = None
    for _, r in df.iterrows():
        cells = [str(v) for v in r.values]
        if prev is not None and cells[0] != "" and prev != cells[0]:
            lines.append("\\midrule")
        prev = cells[0] if cells[0] != "" else prev
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}" + ("}" if fit else "")]
    if notes:
        lines.append(f"\\par\\vspace{{2pt}}\\footnotesize {notes}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def main_table(S, out):
    recs, csvrecs = [], []
    for d in DATASETS:
        sub = S[(S.dataset == d) & (S.tag.isin(MAIN_ROWS))]
        if sub.empty:
            continue
        best = {}
        for m, _ in METRICS:
            means = sub.groupby("tag")[m].mean()
            best[m] = means.idxmin() if m == "test_loss" else means.idxmax()
        first = True
        for t in MAIN_ROWS:
            g = sub[sub.tag == t]
            if g.empty:
                continue
            row = {"Dataset": DNAME[d] if first else "", "Method": MNAME[t], "Seeds": len(g),
                   "Best round (val)": ms(g.best_round_by_val, 1)}
            for m, name in METRICS:
                cell = ms(g[m])
                row[name] = f"\\textbf{{{cell}}}" if best[m] == t else cell
                csvrecs.append({"dataset": d, "method": t, "metric": m,
                                "mean": g[m].mean(), "std": g[m].std(ddof=1), "n": len(g)})
            recs.append(row)
            first = False
    T = pd.DataFrame(recs)
    pd.DataFrame(csvrecs).to_csv(out / "table_main.csv", index=False)
    (out / "table_main.tex").write_text(latex_table(
        T, "Test performance of the validation-selected checkpoint (mean $\\pm$ standard deviation over seeds). "
           "Bold marks the best mean per dataset and metric. Loss is cross-entropy with the dataset's "
           "label smoothing.", "tab:main_results", "llcccccc", fit=True))
    return T


def paired_table(S, out):
    """Per-seed paired differences QCS-FL minus each baseline."""
    recs = []
    for d in DATASETS:
        q = S[(S.dataset == d) & (S.tag == "qcs_fl")].set_index("seed")
        for t in MAIN[:-1] + ["qcs_fl__random_select"]:
            b = S[(S.dataset == d) & (S.tag == t)].set_index("seed")
            common = q.index.intersection(b.index)
            if len(common) == 0:
                continue
            for m, name in METRICS[:3]:
                diff = q.loc[common, m] - b.loc[common, m]
                p = float("nan")
                if wilcoxon is not None and len(common) >= 5 and not np.allclose(diff, 0):
                    try:
                        p = wilcoxon(diff).pvalue
                    except ValueError:
                        pass
                recs.append({"dataset": DNAME[d], "baseline": MNAME[t], "metric": name,
                             "n_seeds": len(common), "mean_diff": diff.mean(),
                             "std_diff": diff.std(ddof=1) if len(common) > 1 else float("nan"),
                             "wins": int((diff > 0).sum()), "wilcoxon_p": p})
    P = pd.DataFrame(recs)
    P.to_csv(out / "table_paired_differences.csv", index=False)
    if not P.empty:
        acc = P[P.metric == "Accuracy"].copy()
        acc["Diff."] = [f"{a:+.4f} $\\pm$ {b:.4f}" if b == b else f"{a:+.4f}"
                        for a, b in zip(acc.mean_diff, acc.std_diff)]
        acc["Wins"] = [f"{w}/{n}" for w, n in zip(acc.wins, acc.n_seeds)]
        acc["Wilcoxon $p$"] = ["--" if p != p else f"{p:.3f}" for p in acc.wilcoxon_p]
        acc["Dataset"] = acc["dataset"].where(acc["dataset"] != acc["dataset"].shift(), "")
        T = acc[["Dataset", "baseline", "Diff.", "Wins", "Wilcoxon $p$"]].rename(columns={"baseline": "Baseline"})
        (out / "table_paired.tex").write_text(latex_table(
            T, "Paired per-seed accuracy difference, QCS-FL minus baseline (same seed and partition). "
               "With five seeds the smallest attainable two-sided Wilcoxon $p$ is 0.0625.",
            "tab:paired", "llccc"))
    return P


def ablation_table(S, out):
    recs = []
    for d in DATASETS:
        sub = S[(S.dataset == d) & (S.tag.isin(ABL))]
        if sub.empty:
            continue
        seeds = sorted(sub[sub.tag == "qcs_fl__no_utility"].seed.unique()) or sorted(sub.seed.unique())
        full = sub[(sub.tag == "qcs_fl") & (sub.seed.isin(seeds))]
        first = True
        for t in ABL:
            g = sub[(sub.tag == t) & (sub.seed.isin(seeds))]
            if g.empty:
                continue
            delta = g.set_index("seed").test_acc - full.set_index("seed").test_acc
            recs.append({"Dataset": DNAME[d] if first else "", "Variant": ANAME[t], "Seeds": len(g),
                         "Accuracy": ms(g.test_acc), "Macro-F1": ms(g.test_macro_f1),
                         "$\\Delta$Acc vs full": "--" if t == "qcs_fl" else ms(delta.dropna())})
            first = False
    T = pd.DataFrame(recs)
    if not T.empty:
        T.to_csv(out / "table_ablation.csv", index=False)
        (out / "table_ablation.tex").write_text(latex_table(
            T, "Remove-one-component ablation of QCS-FL (test metrics, mean $\\pm$ std over the seeds "
               "listed; $\\Delta$ is the paired difference to the full method on the same seeds).",
            "tab:ablation", "llcccc"))
    return T


def mechanism_table(S, R, out):
    recs = []
    for d in DATASETS:
        s = S[(S.dataset == d) & (S.tag == "qcs_fl")]
        r = R[(R.dataset == d) & (R.tag == "qcs_fl")]
        if s.empty:
            continue
        per_seed = r.groupby("seed").agg(gac_a=("mean_gac_active", "mean"), gac_s=("mean_gac_selected", "mean"),
                                         sp=("spearman_reward_gac", "mean"), top3=("top3_reward_gac", "mean"),
                                         rv=("reward_variance", "mean"), jr=("selection_jain", "mean"))
        recs.append({"Dataset": DNAME[d], "GAC (all)": ms(per_seed.gac_a, 3),
                     "GAC (selected)": ms(per_seed.gac_s, 3), "Spearman $\\rho$": ms(per_seed.sp, 3),
                     "Top-3": ms(per_seed.top3, 3), "$\\bar J_{\\mathrm{sel}}$": ms(per_seed.jr, 3),
                     "$J_{\\mathrm{sel}}^{\\mathrm{final}}$": ms(s.selection_jain_final, 3),
                     "$J_{\\mathrm{client}}$": ms(s.client_local_acc_jain, 3), "Reward var.": ms(per_seed.rv, 4)})
    T = pd.DataFrame(recs)
    if not T.empty:
        T.to_csv(out / "table_mechanism.csv", index=False)
        (out / "table_mechanism.tex").write_text(latex_table(
            T, "QCS-FL mechanism diagnostics (per-seed round means, then mean $\\pm$ std over seeds). "
               "$J_{\\mathrm{client}}$ uses the accuracy of the selected global model on each client's own shard.",
            "tab:mechanism", "lcccccccc", fit=True))
    return T


def runtime_table(R, out):
    recs = []
    for d in DATASETS:
        first = True
        for t in MAIN:
            r = R[(R.dataset == d) & (R.tag == t)]
            if r.empty:
                continue
            ps = r.groupby("seed")[["t_local", "t_candidate_eval", "t_aggregate", "t_eval", "t_round"]].mean()
            recs.append({"Dataset": DNAME[d] if first else "", "Method": MNAME[t],
                         "Local training (s)": ms(ps.t_local, 1), "Candidate eval. (s)": ms(ps.t_candidate_eval, 1),
                         "Aggregation (s)": ms(ps.t_aggregate, 2), "Round total (s)": ms(ps.t_round, 1)})
            first = False
    T = pd.DataFrame(recs)
    if not T.empty:
        T.to_csv(out / "table_runtime.csv", index=False)
        (out / "table_runtime.tex").write_text(latex_table(
            T, "Mean wall-clock time per communication round (mean $\\pm$ std over seeds). "
               "Round total includes validation and test evaluation, which is identical across methods.",
            "tab:runtime", "llcccc"))
    return T


def partition_table(S, out, seed=0):
    recs = []
    for d in DATASETS:
        s = S[(S.dataset == d) & (S.tag == "fedavg") & (S.seed == seed)]
        if s.empty:
            s = S[(S.dataset == d) & (S.seed == seed)]
        if s.empty:
            continue
        s = s.iloc[0]
        for i, (n, h) in enumerate(zip(s.shard_sizes, s.entropy)):
            recs.append({"Dataset": DNAME[d] if i == 0 else "", "Client": i, "Samples $n_i$": n,
                         "Class entropy": f"{h:.3f}"})
    T = pd.DataFrame(recs)
    if not T.empty:
        (out / "table_partition.tex").write_text(latex_table(
            T, f"Client partition statistics (seed {seed}; each seed uses its own Dirichlet draw).",
            "tab:partition", "lccc").replace("table*", "table"))
    return T


def band(ax, df, col, label):
    g = df.groupby("round")[col]
    m, s = g.mean(), g.std(ddof=1).fillna(0)
    ax.plot(m.index, m.values, marker="o", ms=3, lw=1.6, label=label)
    ax.fill_between(m.index, m - s, m + s, alpha=0.18)


def figures(S, R, C, out):
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 9})
    for col, ylab, fname in [("test_acc", "Test accuracy", "fig_conv_accuracy"),
                             ("test_loss", "Test loss", "fig_conv_loss"),
                             ("test_macro_f1", "Test Macro-F1", "fig_conv_macro_f1"),
                             ("test_weighted_f1", "Test Weighted-F1", "fig_conv_weighted_f1")]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, d in zip(axes, DATASETS):
            for t in MAIN:
                r = R[(R.dataset == d) & (R.tag == t)]
                if not r.empty:
                    band(ax, r, col, MNAME[t])
            ax.set_title(DNAME[d])
            ax.set_xlabel("Communication round")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
        axes[0].legend()
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{fname}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, ylab) in zip(axes, [("mean_gac_active", "Mean GAC (all candidates)"),
                                      ("selection_jain", "Selection Jain index"),
                                      ("reward_variance", "Reward variance")]):
        for d in DATASETS:
            r = R[(R.dataset == d) & (R.tag == "qcs_fl")].copy()
            if not r.empty:
                r[col] = pd.to_numeric(r[col], errors="coerce")
                band(ax, r, col, DNAME[d])
        ax.set_xlabel("Communication round")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_qcs_dynamics.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, d in zip(axes, DATASETS):
        s = S[(S.dataset == d) & (S.tag == "qcs_fl")]
        if s.empty:
            continue
        counts = np.array(s.selection_counts.tolist(), dtype=float)
        x = np.arange(counts.shape[1])
        ax.bar(x, counts.mean(0), yerr=counts.std(0, ddof=1) if len(counts) > 1 else None,
               capsize=4, edgecolor="black")
        ax.set_xticks(x)
        ax.set_title(DNAME[d])
        ax.set_xlabel("Client")
        ax.set_ylabel("Selection count")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_selection_counts.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, d in zip(axes, DATASETS):
        s = S[(S.dataset == d) & (S.tag == "qcs_fl")]
        for _, row in s.iterrows():
            ax.scatter(row.entropy, row.final_reward, s=40, alpha=0.7, label=f"seed {row.seed}")
        ax.set_title(DNAME[d])
        ax.set_xlabel("Client class entropy")
        ax.set_ylabel("Final reward state")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_entropy_reward.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def completeness(S, out):
    grid = S.groupby(["dataset", "tag"]).seed.apply(lambda x: ",".join(map(str, sorted(x)))).reset_index()
    grid.to_csv(out / "completed_runs.csv", index=False)
    early = S[S.completed_rounds < S.requested_rounds]
    if len(early):
        print("WARNING: runs that stopped before the requested rounds:")
        print(early[["dataset", "tag", "seed", "completed_rounds", "requested_rounds"]])
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", default="", help="comma list, e.g. 5,6,7,8,9 (default: all)")
    ap.add_argument("--extra", action="append", default=[],
                    help="extra QCS-FL variant as tag=Label; shown in main and ablation tables")
    a = ap.parse_args()
    for item in a.extra:
        tag, label = item.split("=", 1)
        MNAME[tag] = label
        ANAME[tag] = label
        if tag not in MAIN_ROWS:
            MAIN_ROWS.append(tag)
        if tag not in ABL:
            ABL.append(tag)
    out = Path(a.out or Path(a.results) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    S, R, C = load(a.results)
    if a.seeds:
        keep = [int(x) for x in a.seeds.split(",")]
        S, R, C = S[S.seed.isin(keep)], R[R.seed.isin(keep)], C[C.seed.isin(keep)]
        if S.empty:
            raise SystemExit(f"No runs for seeds {keep}")
    print(completeness(S, out).to_string(index=False))
    print("\nMAIN RESULTS\n", main_table(S, out).to_string(index=False))
    paired_table(S, out)
    print("\nABLATION\n", ablation_table(S, out).to_string(index=False))
    print("\nMECHANISM\n", mechanism_table(S, R, out).to_string(index=False))
    print("\nRUNTIME\n", runtime_table(R, out).to_string(index=False))
    partition_table(S, out)
    figures(S, R, C, out)
    print(f"\nAll tables (.tex/.csv) and figures (.pdf/.png) written to {out}")


if __name__ == "__main__":
    main()
