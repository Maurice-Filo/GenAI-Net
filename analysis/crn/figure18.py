"""Plot exact maxRPA certificates by the manuscript's five RPA ablation paths.

Run from the repository root:
  .venv/bin/python -m comparisons.search_exploration.plot_rpa_maxrpa_ablation

Counts each labelled topology once per run and gives each of 20 seeds equal
weight. Uses the existing exact audit; never runs simulations or refits rates.
Only certificates with set points independent of u_2 enter plotted numerators;
all qualifying topologies remain in the denominators.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper/biomolecular_full_duplex_rewrite"
ARMS = ["control", "independent-union", "llm-to-rl", "rl-to-llm", "full"]
LABELS = ["No LLM", "Independent", "Insertion", "Return", "Full duplex"]
# Match proposed_results_figures.py, figure4_portfolios_and_robustness.
COLORS = ["#168577", "#737980", "#D58B28", "#167CAB", "#943C87"]


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return json.load(f)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(selection, certificates, reference):
    lookup = {tuple(n["reaction_ids"]): n for n in certificates["networks"]}
    if len(lookup) != len(certificates["networks"]):
        raise ValueError("Duplicate audited topology")
    denominators = {(r["arm"], int(r["seed"])): int(r["qualified_topologies"])
                    for r in reference}
    expected = {(arm, seed) for arm in ARMS for seed in range(1, 21)}
    if set(denominators) != expected or len(reference) != len(expected):
        raise ValueError("Expected the paper's five arms with 20 seeds each")
    rows, membership = [], []
    for run in selection["runs"]:
        topologies = sorted({
            tuple(sorted(selection["candidates"][m["candidate"]]["reaction_ids"]))
            for m in run["members"]})
        key = (run["arm"], int(run["seed"]))
        if len(topologies) != denominators[key]:
            raise ValueError(f"Topology denominator differs from paper: {key}")
        passes = robust = stochastic = 0
        for topology in topologies:
            network = lookup[topology]
            pairs = [p for p in network["pairs"] if p["passed"]]
            disturbance = network["reaction_names"].index("output_removal_u2")
            passes += bool(pairs)
            robust += any(disturbance not in (p["a"], p["b"]) for p in pairs)
            stochastic += any(p["stochastic_reactants"] for p in pairs)
        total = len(topologies)
        if not total or not 0 <= robust <= passes <= total:
            raise ValueError(f"Invalid counts for {key}")
        rows.append(dict(
            arm=key[0], seed=key[1], qualified_topologies=total,
            structural_maxrpa=passes, u2_independent_maxrpa=robust,
            u2_dependent_only_maxrpa=passes-robust,
            stochastic_structural_maxrpa=stochastic,
            structural_percent=100*passes/total, u2_independent_percent=100*robust/total))
        membership.append(dict(arm=key[0], seed=key[1], reaction_ids=topologies))
    if {(r["arm"], r["seed"]) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate run membership")
    return sorted(rows, key=lambda r: (ARMS.index(r["arm"]), r["seed"])), membership


def plot(rows, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 10, "axes.titlesize": 11,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.5))
    fig.subplots_adjust(left=.085, right=.985, top=.79, bottom=.30, wspace=.27)
    fig.suptitle("Structural maxRPA across RPA ablation paths", x=.075,
                 y=.97, ha="left", fontsize=15, fontweight="bold")
    fig.text(.075, .907, r"Qualifying topologies · 20 seeds per path · Set points independent of $u_2$",
             color="#50565C", fontsize=10)
    jitter = np.random.default_rng(42).uniform(-.17, .17, 20)
    bootstrap = np.random.default_rng(20261020).integers(0, 20, size=(20000, 20))
    summaries = [dict(arm=arm, label=label, runs=20)
                 for arm, label in zip(ARMS, LABELS)]
    for ax, key, title, ylabel in [
        (axes[0], "u2_independent_percent",
         "A  Fraction with a certificate", "Qualifying topologies (%)"),
        (axes[1], "u2_independent_maxrpa",
         "B  Number with a certificate", "Certified topologies per run"),
    ]:
        for i, (arm, color) in enumerate(zip(ARMS, COLORS)):
            rr = [r for r in rows if r["arm"] == arm]
            values = np.array([r[key] for r in rr], float)
            mean, median = values.mean(), np.median(values)
            lo, hi = np.quantile(values[bootstrap].mean(axis=1), [.025, .975])
            if np.ptp(values) > 0:
                parts = ax.violinplot(values, positions=[i], widths=.74, showextrema=False)
                for body in parts["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor("none")
                    body.set_alpha(.18)
            ax.scatter(i+jitter, values, color=color, s=22, alpha=.82,
                       edgecolor="white", linewidth=.4, zorder=3)
            ax.hlines(median, i-.19, i+.19, color="#20252A", lw=2.4, zorder=5)
            # Offset the mean so its interval does not cover the median or seed dots.
            ax.errorbar(i+.25, mean, yerr=[[mean-lo], [hi-mean]], fmt="D",
                        markersize=5, markerfacecolor="white", markeredgewidth=1.2,
                        capsize=3, color="#20252A", lw=1.1, zorder=4)
            for value, y in [(mean, -.19), (median, -.28)]:
                ax.text(i, y, f"{value:.1f}" + ("%" if key.endswith("percent") else ""),
                        ha="center", va="top", transform=ax.get_xaxis_transform(),
                        fontsize=10, color=color, fontweight="bold")
            summaries[i].update({
                f"{key}_mean": float(mean), f"{key}_median": float(median),
                f"{key}_ci95_low": float(lo), f"{key}_ci95_high": float(hi)})
        for label, y in [("Mean", -.19), ("Median", -.28)]:
            ax.text(-.09, y, label, ha="right", va="top", transform=ax.transAxes,
                    fontsize=9, color="#50565C")
        ax.set_title(title, loc="left", pad=12)
        ax.set(xticks=range(5), xticklabels=LABELS, ylabel=ylabel, xlim=(-.55, 4.55))
        ax.set_ylim(-3 if key.endswith("percent") else -4,
                    104 if key.endswith("percent") else
                    max(r[key] for r in rows)*1.10)
        if key.endswith("percent"):
            ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#E8EBEE", lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(width=.7, length=3.5)
        for spine in ax.spines.values():
            spine.set_linewidth(.7)
    fig.legend(handles=[
        Line2D([], [], marker="o", color="#737980", linestyle="none",
               markersize=5, label="Individual seed"),
        Line2D([], [], color="#20252A", linewidth=2.4, label="Median"),
        Line2D([], [], marker="D", markerfacecolor="white", color="#20252A",
               linewidth=1.1, markersize=5, label="Mean + 95% bootstrap CI"),
    ], loc="lower center", bbox_to_anchor=(.54, .025), ncol=3,
        frameon=False, fontsize=9, columnspacing=2.5)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(output / f"figure_maxrpa_ablation.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)
    return summaries


def checked_rows(folder):
    from maxrpa import check_network
    with gzip.open(folder / 'networks.json.gz', 'rt') as f:
        inputs = json.load(f)
    with gzip.open(folder / 'membership.json.gz', 'rt') as f:
        membership = json.load(f)
    certificates = {}
    for network in inputs['topologies']:
        ids = tuple(network['reaction_ids'])
        reactions = inputs['fixed'] + [inputs['catalog'][str(i)] for i in ids]
        pairs = check_network(reactions, ['X_1','X_2','X_3'], ['X_3'])['pairs']
        passing = [p for p in pairs if p['passed']]
        certificates[ids] = (bool(passing), any(1 not in (p['a'],p['b']) for p in passing),
                             any(p['stochastic_reactants'] for p in passing))
    with (folder/'ablation_per_run.csv').open() as stream:
        reference = {(r['arm'],int(r['seed'])):r for r in csv.DictReader(stream)}
    rows = []
    for run in membership:
        ids = {tuple(x) for x in run['reaction_ids']}
        total = len(ids)
        structural, independent, stochastic = map(sum,zip(*(certificates[key] for key in ids)))
        row = dict(arm=run['arm'], seed=run['seed'], qualified_topologies=total, structural_maxrpa=structural,
                   u2_independent_maxrpa=independent, u2_dependent_only_maxrpa=structural-independent,
                   stochastic_structural_maxrpa=stochastic, structural_percent=100*structural/total,
                   u2_independent_percent=100*independent/total)
        ref = reference.pop((row['arm'],row['seed']))
        for key in row.keys()-{'arm'}:
            np.testing.assert_allclose(row[key],float(ref[key]))
        rows.append(row)
    assert not reference
    return rows


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent/'maxrpa_audit'
    plot(checked_rows(folder), folder)
