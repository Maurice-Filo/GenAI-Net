"""Reanalyse saved optical endpoints with the existing CRN Wilcoxon/Pratt test.

Writes separate reporting artifacts; never modifies the frozen optical protocol,
original mean-sign-flip statistics, or run data. No simulations or LLM calls.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import PermutationMethod, wilcoxon

from paired import exact_pratt_p, holm


FAMILY = "full_vs_three_channel_ablations_matched_evaluations"
NAMES = {"dielectric_6": "Dielectric 6", "dielectric_12": "Dielectric 12",
         "metal_dielectric_8": r"Metal--dielectric 8", "notch_550": "Notch",
         "two_band": "Two-band", "broadband_absorber": "Broadband absorber"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.campaign
    with (source / "endpoints.csv").open() as stream:
        endpoints = list(csv.DictReader(stream))
    indexed = {(r["target"], r["method"], int(r["seed"])): r for r in endpoints}
    assert len(indexed) == len(endpoints), "Duplicate endpoint identities"
    original = json.loads((source / "statistics.json").read_text())
    family = original["families"][FAMILY]
    assert family["status"] == "complete" and len(family["results"]) == 18
    seeds = sorted({int(r["seed"]) for r in endpoints})
    assert len(seeds) == 10
    results = []
    for old in family["results"]:
        target, contrast = old["target"], old["contrast"]
        other = contrast.split("-vs-")[1]
        selected = {m: [indexed[target, m, s] for s in seeds] for m in ("full", other)}
        assert {int(r["display_allowance"]) for rows in selected.values() for r in rows} == {old["matched_allowance"]}
        a, b = [np.array([float(r["loss_at_display_allowance"]) for r in selected[m]]) for m in (other, "full")]
        differences = np.where(np.isclose(a, b, rtol=1e-9, atol=1e-12), 0., a-b)
        p = exact_pratt_p(differences)
        # Independent exhaustive implementation, not an asymptotic approximation.
        scipy_p = float(wilcoxon(differences, zero_method="pratt", alternative="two-sided",
            method=PermutationMethod(n_resamples=np.inf)).pvalue) if np.any(differences) else 1.
        assert p == scipy_p, (target, contrast, p, scipy_p)
        assert np.isclose(float((a-b).mean()), old["mean_difference"], rtol=1e-12, atol=1e-15)
        assert (a > 0).all(), "Percentage reductions require positive comparator losses"
        results.append(dict(target=target, contrast=contrast, n=len(seeds),
            matched_allowance=old["matched_allowance"], mean_difference=float((a-b).mean()),
            median_paired_loss_reduction_percent=float(100 * (1 - np.median(b/a))),
            ties=int(sum(differences == 0)), p_raw=p, previous_p_raw=old["p_raw"],
            previous_p_holm=old["p_holm"], paired_differences=differences.tolist()))
    for row, adjusted in zip(results, holm([r["p_raw"] for r in results])):
        row.update(p_holm=adjusted, family_size=18,
            significance_changed=bool((adjusted < .05) != (row["previous_p_holm"] < .05)))
    # Exercise the zero/tied-rank convention as well: the actual endpoints contain no zeros.
    for d in ([0., 0., 1., -1., 2., -3.], [0., 0., 0.], [0., 1., 1., 1.]):
        expected = float(wilcoxon(d, zero_method="pratt", alternative="two-sided",
            method=PermutationMethod(n_resamples=np.inf)).pvalue) if np.any(d) else 1.
        assert exact_pratt_p(d) == expected
    metadata = dict(test="Two-sided exact paired Wilcoxon signed-rank sign-permutation test; Pratt zeros",
        family=FAMILY, family_size=18, loss_tie_rtol=1e-9, loss_tie_atol=1e-12,
        change_note="The paper uses the same paired signed-rank test for optical and CRN comparisons. The previous_p fields report the original sign-flip tests of mean differences.",
        source_campaign=str(args.campaign.resolve()), seeds=seeds,
        displayed_effect="Median paired percentage reduction: 100*(1-median(Full/comparator)); positive favors Full duplex.",
        source_sha256={n: hashlib.sha256((source/n).read_bytes()).hexdigest() for n in ("endpoints.csv", "statistics.json")},
        validation="All 18 tests and three zero/tie examples agree exactly with exhaustive SciPy Wilcoxon/Pratt permutations.",
        results=results)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "channel_tests_pratt.json").write_text(json.dumps(metadata, indent=2)+"\n")
    with (args.output / "channel_tests_pratt.csv").open("w") as stream:
        fields = [k for k in results[0] if k != "paired_differences"]
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(results)
    caption = (r"Full-duplex reductions in best spectral MAE at matched evaluation allowances across ten "
        r"matched seeds per target. Entries show median paired percentage reductions; parentheses report "
        r"Holm-18 adjusted $p$-values from two-sided exact Wilcoxon signed-rank sign-permutation tests "
        r"with Pratt handling of zeros. Loss ties use the tolerances in Appendix~B.4. "
        r"Bold effects indicate adjusted $p<0.05$.")
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\begingroup", r"\small",
        r"\setlength{\tabcolsep}{7pt}", r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        r"Target & Full vs Independent & Full vs Insertion & Full vs Return \\", r"\midrule"]
    for target, label in NAMES.items():
        comparisons = [next(r for r in results if r["target"] == target and r["contrast"] == "full-vs-"+m)
                       for m in ("independent", "insertion", "return")]
        cells, p_cells = [], []
        for row in comparisons:
            reduction = row["median_paired_loss_reduction_percent"]
            effect = f"{abs(reduction):.1f}" + r"\% " + ("lower" if reduction >= 0 else "higher")
            cells.append(r"\textbf{"+effect+"}" if row["p_holm"] < .05 else effect)
            p_cells.append(r"{\footnotesize ("+f"{row['p_holm']:.4g}"+")}")
        lines.append(label + " & " + " & ".join(cells) + r" \\")
        lines.append(" & " + " & ".join(p_cells) + r" \\")
        if target != list(NAMES)[-1]:
            lines.append(r"\addlinespace[5pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\caption{"+caption+"}",
                  r"\label{tab:opto-channel-tests}", r"\end{table}"])
    (args.output / "channel_tests_pratt.tex").write_text("\n".join(lines)+"\n")
    print(json.dumps({"comparisons": len(results), "significance_changes": sum(r["significance_changed"] for r in results),
        "zero_differences": sum(r["ties"] for r in results), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
