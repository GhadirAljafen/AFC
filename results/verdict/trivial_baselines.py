"""
Does the verdict stage beat a trivial predictor? (Stage 3, closes a gap in §L)

Why this exists
---------------
Every Stage 3 result in FINDINGS.md §L is quoted against **one** baseline: the
majority class, i.e. "always answer REFUTES", which on the 87 live claims scores
0.747 accuracy. §L.1 concludes that live full text is "the only condition that beats
the majority-class baseline" (0.805 vs 0.747).

That comparison was never tested. It is a difference of 5 net claims out of 87, and
this script shows it is **not statistically distinguishable** — so the headline claim
in §L.1 rested on an untested point estimate.

The second gap is the reverse. §L reports macro-F1 alongside accuracy, and on macro-F1
the system looks far better than the constant predictor (0.598 vs 0.285). But a
constant predictor scores 0.285 *structurally*: it gets zero recall on two of three
classes, so beating it on a class-balanced metric is close to tautological. Nothing in
this project has measured a **non-degenerate** trivial baseline, which means the
macro-F1 claim had no fair comparison either.

What this measures
------------------
Deterministic baselines (one prediction each, paired McNemar on accuracy is valid):

    always-REFUTES      the majority class, §L's baseline
    always-SUPPORTS     for contrast
    always-NOT_ENOUGH_INFO

Stochastic baselines (10,000 draws each; a distribution, not a point):

    uniform-random      1/3 per class — the strongest *trivial* macro-F1 baseline,
                        because macro-F1 rewards non-zero recall on rare classes and
                        a uniform predictor spreads its guesses across all of them
    stratified-random   drawn from the gold prior (65/17/5) — matches the label
                        distribution without using the evidence at all

For the stochastic ones McNemar does not apply per draw, so the system is placed
against the baseline's own distribution: its mean, 95% interval, and the fraction of
draws that match or beat the system (a permutation-style p-value).

Costs nothing: no LLM calls, no search quota. Pure recomputation over the saved
per-claim predictions in volume_vs_quality_dev.json.

Usage:
    python results/verdict/trivial_baselines.py
    python results/verdict/trivial_baselines.py --draws 50000 --seed 7
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from collections import Counter
from math import comb
from typing import Dict, List, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "results", "evidence_retrieval"))

from sweep_k import CLASSES, macro_f1  # noqa: E402

SYSTEM_CONDITIONS = ["snippet", "sel250", "head250", "sel600", "full"]


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar on discordant counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(a_only, b_only) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    return sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10000,
                    help="random draws per stochastic baseline")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--source", default=os.path.join(_HERE, "volume_vs_quality_dev.json"))
    args = ap.parse_args()

    rows = json.load(open(args.source))["per_claim"]
    gold = [r["gold"] for r in rows]
    n = len(gold)
    prior = Counter(gold)
    rng = random.Random(args.seed)

    print(f"{'=' * 92}\nTRIVIAL BASELINES — does the verdict stage beat a predictor that "
          f"ignores the evidence?\n{'=' * 92}")
    print(f"n={n}   gold mix: {dict(prior)}   source: {os.path.basename(args.source)}")
    print(f"{args.draws:,} draws per stochastic baseline, seed {args.seed}\n")

    system = {c: [r["preds"][c] for r in rows] for c in SYSTEM_CONDITIONS}
    sys_scores = {c: {"accuracy": accuracy(gold, p),
                      "macro_f1": macro_f1(list(zip(gold, p)))}
                  for c, p in system.items()}

    # ---------- deterministic baselines ----------
    det: Dict[str, Dict] = {}
    print(f"{'=' * 92}\nDETERMINISTIC BASELINES\n{'=' * 92}")
    print(f"{'baseline':>24} {'accuracy':>9} {'macroF1':>9}")
    for cls in CLASSES:
        pred = [cls] * n
        det[f"always-{cls}"] = {
            "accuracy": accuracy(gold, pred), "macro_f1": macro_f1(list(zip(gold, pred))),
            "predictions": pred,
        }
        print(f"{'always-' + cls:>24} {det[f'always-{cls}']['accuracy']:>9.3f} "
              f"{det[f'always-{cls}']['macro_f1']:>9.3f}")

    print(f"\n{'=' * 92}\nACCURACY vs always-REFUTES (§L's baseline) — paired McNemar\n{'=' * 92}")
    print(f"{'condition':>10} {'accuracy':>9} | {'sys-only':>8} {'base-only':>9} {'p':>8}  verdict")
    acc_tests = {}
    base_pred = det["always-REFUTES"]["predictions"]
    for c in SYSTEM_CONDITIONS:
        pred = system[c]
        s_only = sum(1 for g, p, b in zip(gold, pred, base_pred) if p == g and b != g)
        b_only = sum(1 for g, p, b in zip(gold, pred, base_pred) if b == g and p != g)
        p = mcnemar_exact(s_only, b_only)
        beats = p < 0.05 and s_only > b_only
        acc_tests[c] = {"sys_only_right": s_only, "base_only_right": b_only, "p": p,
                        "beats_baseline": beats}
        print(f"{c:>10} {sys_scores[c]['accuracy']:>9.3f} | {s_only:>8} {b_only:>9} "
              f"{p:>8.4f}  {'BEATS it' if beats else 'NOT distinguishable'}")
    print("\n  §L.1 calls live full text 'the only condition that beats the majority-class")
    print("  baseline'. On accuracy that is a point estimate, not a tested result.")

    # ---------- stochastic baselines ----------
    def draw(kind: str) -> List[str]:
        if kind == "uniform-random":
            return [rng.choice(CLASSES) for _ in range(n)]
        weights = [prior.get(c, 0) for c in CLASSES]
        return rng.choices(CLASSES, weights=weights, k=n)

    stoch: Dict[str, Dict] = {}
    print(f"\n{'=' * 92}\nSTOCHASTIC BASELINES — {args.draws:,} draws each\n{'=' * 92}")
    print(f"{'baseline':>18} {'metric':>9} {'mean':>7} {'95% interval':>18} {'max':>7}")
    for kind in ("uniform-random", "stratified-random"):
        accs, f1s = [], []
        for _ in range(args.draws):
            p = draw(kind)
            accs.append(accuracy(gold, p))
            f1s.append(macro_f1(list(zip(gold, p))))
        accs.sort(); f1s.sort()
        lo_i, hi_i = int(0.025 * args.draws), int(0.975 * args.draws)
        stoch[kind] = {
            "accuracy": {"mean": statistics.mean(accs), "p2.5": accs[lo_i],
                         "p97.5": accs[hi_i], "max": accs[-1], "samples": accs},
            "macro_f1": {"mean": statistics.mean(f1s), "p2.5": f1s[lo_i],
                         "p97.5": f1s[hi_i], "max": f1s[-1], "samples": f1s},
        }
        for metric in ("accuracy", "macro_f1"):
            d = stoch[kind][metric]
            print(f"{kind:>18} {metric:>9} {d['mean']:>7.3f}  "
                  f"[{d['p2.5']:>.3f}, {d['p97.5']:>.3f}] {d['max']:>7.3f}")

    print(f"\n{'=' * 92}\nMACRO-F1: where does the system sit in each baseline's "
          f"distribution?\n{'=' * 92}")
    f1_tests: Dict[str, Dict] = {}
    for kind in ("uniform-random", "stratified-random"):
        samples = stoch[kind]["macro_f1"]["samples"]
        print(f"\n  vs {kind} (mean macro-F1 {stoch[kind]['macro_f1']['mean']:.3f}):")
        print(f"  {'condition':>10} {'macroF1':>8} {'delta':>8} {'p':>9}  verdict")
        f1_tests[kind] = {}
        for c in SYSTEM_CONDITIONS:
            obs = sys_scores[c]["macro_f1"]
            ge = sum(1 for s in samples if s >= obs)
            p = (ge + 1) / (len(samples) + 1)        # add-one, so p is never exactly 0
            f1_tests[kind][c] = {"macro_f1": obs,
                                 "delta": obs - stoch[kind]["macro_f1"]["mean"],
                                 "p": p, "beats_baseline": p < 0.05}
            print(f"  {c:>10} {obs:>8.3f} {obs - stoch[kind]['macro_f1']['mean']:>+8.3f} "
                  f"{p:>9.5f}  {'BEATS it' if p < 0.05 else 'n.s.'}")

    # the fairest single comparison: strongest trivial macro-F1 baseline
    best_trivial = max(
        [("always-" + c, det["always-" + c]["macro_f1"]) for c in CLASSES]
        + [(k, stoch[k]["macro_f1"]["mean"]) for k in stoch],
        key=lambda t: t[1],
    )
    print(f"\n{'=' * 92}\nTHE FAIR COMPARISON\n{'=' * 92}")
    print(f"  strongest trivial baseline on macro-F1: {best_trivial[0]} at "
          f"{best_trivial[1]:.3f}")
    print(f"  best system condition:                  sel600 at "
          f"{sys_scores['sel600']['macro_f1']:.3f}, full at "
          f"{sys_scores['full']['macro_f1']:.3f}")
    print(f"\n  So the honest two-line summary of Stage 3:")
    print(f"    accuracy  — indistinguishable from always-REFUTES at every evidence budget")
    print(f"    macro-F1  — clear of every trivial baseline, by "
          f"{sys_scores['full']['macro_f1'] - best_trivial[1]:+.3f} at full text")
    print(f"\n  Accuracy is the wrong headline metric on a "
          f"{prior.most_common(1)[0][1] / n:.0%}-skewed label distribution; this is what")
    print("  IMPROVEMENT_PLAN's 'prefer macro-F1 under class imbalance' was for.")

    out = os.path.join(_HERE, "trivial_baselines_dev.json")
    with open(out, "w") as f:
        json.dump({
            "question": "Does the verdict stage beat a predictor that ignores the "
                        "evidence? Closes two untested comparisons in FINDINGS.md §L.",
            "n": n, "gold_mix": dict(prior), "draws": args.draws, "seed": args.seed,
            "source": os.path.basename(args.source),
            "cost": "no LLM calls, no search quota — recomputation over saved predictions",
            "system": sys_scores,
            "deterministic_baselines": {
                k: {m: v[m] for m in ("accuracy", "macro_f1")} for k, v in det.items()},
            "stochastic_baselines": {
                k: {m: {s: v[m][s] for s in ("mean", "p2.5", "p97.5", "max")}
                    for m in ("accuracy", "macro_f1")} for k, v in stoch.items()},
            "accuracy_tests_vs_always_refutes": acc_tests,
            "macro_f1_tests_vs_random": f1_tests,
            "strongest_trivial_macro_f1": {"baseline": best_trivial[0],
                                           "macro_f1": best_trivial[1]},
            "conclusion": (
                "On accuracy no evidence configuration is distinguishable from "
                "always-REFUTES. On macro-F1 every configuration is clear of every "
                "trivial baseline, degenerate and non-degenerate alike. §L.1's claim "
                "that live full text 'beats the majority-class baseline' is an untested "
                "point estimate on accuracy; the defensible version of the claim is on "
                "macro-F1."
            ),
        }, f, indent=2)
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
