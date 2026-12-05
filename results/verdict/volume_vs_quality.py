"""
Is the full-text advantage MORE text or BETTER text? (Stage 3, FINDINGS.md L.6 item 1)

FINDINGS.md §L.4 established that replacing search snippets with fetched article
passages is worth **+0.150 accuracy** on live evidence (paired 17:4, p=0.0072) — the
largest measured improvement in the project. But the two conditions differ in *two*
ways at once:

    snippet   157 chars, written by Google to summarise a page
    full text 1,535 chars, claim-relevant paragraphs extracted from the article

So "more text" and "better text" are confounded, and §L.6 names separating them as the
single most informative remaining experiment. This is that experiment.

The manipulation
----------------
Hold retrieval, document choice and selection *mechanism* constant; vary only the
character budget handed to `select_passages`:

    snippet              no enrichment                      (~157 chars)
    sel250    budget  250 chars   <- matches the oracle's ~246
    sel600    budget  600 chars
    full      budget 4000 chars   <- the §L.4 condition       (~1,535 chars)

Reading the result:

    sel250 ~= full      -> BETTER TEXT. 250 chars of article prose beats 157 chars of
                           snippet, and volume beyond that buys nothing.
    sel250 ~= snippet   -> MORE TEXT. The gain needs the volume; short article prose
                           is no better than a short snippet.
    in between          -> both contribute, and the curve says where it saturates.

The oracle comparison this enables
----------------------------------
§L.1 found gold answers (~246 chars) score 0.747 — exactly the majority baseline —
while live full text (1,535 chars) scores 0.828. `sel250` is the missing cell: live
article prose at the *oracle's own length*. If sel250 beats the oracle, live retrieval
wins on text quality at matched volume, which is a much stronger claim than §L.1's
"reaches gold-evidence quality".

`head250`, and why it carries the inference
-------------------------------------------
`head250` takes the *full* enrichment and truncates to 250 characters, bypassing
claim-relevant paragraph selection.

It was added as a control on selection, but a smoke run showed it is the **cleaner
volume contrast of the two**, for a reason worth stating up front. `ContentFetcher.enrich`
keeps the original snippet whenever the selected passages come out SHORTER than it
(content_fetch.py:196 — "extraction added nothing useful"). At a 250-char budget that
guard fires often, so `sel250` is a *hybrid*: article prose where extraction beat the
snippet, snippet everywhere else. Measured on 3 claims it came out at 179 mean chars
with 1.67 of 3 documents enriched, not the ~250 the budget implies.

`head250` has no such gap — every document carries real article text, merely truncated
(193 mean chars, 1.83 enriched on the same 3 claims). So:

    head250 vs snippet   the clean "better text at matched volume?" test
    sel250  vs head250   does relevance selection help at a tight budget?
    sel250               reported, but read with its enrichment rate alongside

This is reported rather than engineered around: forcing enrichment past the guard would
measure a code path production never takes. Every condition therefore reports
`mean_enriched` and `claims_with_zero_enriched`, so a drift toward the snippet condition
is visible instead of silent.

Zero search quota
-----------------
Retrieval replays the exact queries recorded in live_loop_dev.json from the disk cache,
reusing live_evidence_verdict.py's machinery. Pages come from .cache/pages. Nothing
reaches a search provider.

Run-to-run variance
-------------------
Verdict calls run at temperature 0.2 uncached (§L.5), so a single run is not a
measurement. `--repeat N` scores every condition N times and reports a majority-vote
label per claim. Evidence variants are built ONCE per claim and reused across runs, so
repeats cost only verdict calls.

Usage:
    python results/verdict/volume_vs_quality.py --repeat 3
    python results/verdict/volume_vs_quality.py --limit 6 --repeat 1   # smoke test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from collections import Counter
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "results", "evidence_retrieval"))

from averitec import default_data_dir, evaluable, load_split  # noqa: E402
from sweep_k import CLASSES, LABEL_MAP, macro_f1  # noqa: E402
from fulltext_verdict import mcnemar  # noqa: E402

# Reuse the replay machinery rather than reimplementing it, so retrieval here is
# byte-identical to what §L measured.
from live_evidence_verdict import NoLiveSearch, ReplayRetrievalAgent  # noqa: E402

from factcheck_agent.agents.evidence_selection import EvidenceSelectionAgent  # noqa: E402
from factcheck_agent.agents.reasoning_and_verdict import ReasoningAndVerdictAgent  # noqa: E402
from factcheck_agent.config import get_config  # noqa: E402
from factcheck_agent.content_fetch import ContentFetcher  # noqa: E402
from factcheck_agent.llm_client import get_default_llm_client  # noqa: E402
from factcheck_agent.models import Claim  # noqa: E402

# Character budgets handed to select_passages. 250 matches the oracle's ~246.
BUDGETS = {"sel250": 250, "sel600": 600, "full": 4000}
HEAD_TRUNC = 250           # head250 control: truncate `full` to this many chars
CONDITIONS = ["snippet", "sel250", "head250", "sel600", "full"]


def _chars(snips) -> float:
    return statistics.mean([len(e.text) for e in snips]) if snips else 0.0


def _n_enriched(snips) -> int:
    return sum(1 for e in snips if (e.metadata or {}).get("full_text") == "true")


async def build_variants(record: Dict, claim_obj, llm, search, fetchers) -> Optional[Dict]:
    """Replay retrieval once, then build every evidence variant for one claim.

    Deterministic given the caches, so this runs once per claim no matter how many
    scoring repeats follow.
    """
    queries = list(record["round1"]["queries"])
    if record.get("round2"):
        queries += record["round2"]["queries"]
    if not queries:
        return None

    agent = ReplayRetrievalAgent(
        llm=llm, search_client=search, recorded_queries=queries,
        max_results_per_query=5,
    )
    normalized = Claim(id=record["claim_id"], raw_text=claim_obj.claim)
    evidence = await agent.retrieve_evidence(normalized, max_queries=len(queries))
    if not evidence:
        return None

    selected = EvidenceSelectionAgent().select(
        normalized, evidence, k=get_config().MAX_EVIDENCE_SOURCES
    )
    claim_text = normalized.normalized_text or normalized.raw_text

    variants: Dict[str, list] = {"snippet": selected}
    for name, fetcher in fetchers.items():
        variants[name] = await fetcher.enrich(selected, claim_text, top_k=3)

    # head250 control: same text as `full`, blind head truncation, no re-selection.
    variants["head250"] = [
        e.model_copy(update={"text": e.text[:HEAD_TRUNC]}) if len(e.text) > HEAD_TRUNC else e
        for e in variants["full"]
    ]

    return {
        "claim_id": record["claim_id"],
        "claim": claim_obj.claim[:110],
        "gold": LABEL_MAP.get(record["gold_label"]),
        "normalized": normalized,
        "retrieved_fact_check": bool(
            record["round1"]["fact_check"] or (record.get("round2") or {}).get("fact_check")
        ),
        "variants": variants,
        "chars": {c: round(_chars(variants[c]), 1) for c in CONDITIONS},
        "n_enriched": {c: _n_enriched(variants[c]) for c in CONDITIONS},
    }


async def score_once(bundle: Dict, verdict_agent) -> Dict[str, str]:
    """One verdict per condition for one claim. Stochastic (temperature 0.2).

    Takes a shared agent so its observability counters (llm_errors, parse_failures)
    aggregate across the whole run — a per-claim agent would reset them and hide a
    systematic API failure behind a wall of NOT_ENOUGH_INFO verdicts.
    """
    preds: Dict[str, str] = {}
    for cond in CONDITIONS:
        v = await verdict_agent.decide(bundle["normalized"], bundle["variants"][cond])
        preds[cond] = v.label
    return preds


def summarise(rows: List[Dict], cond: str) -> Dict:
    pairs = [(r["gold"], r["preds"][cond]) for r in rows]
    preds = Counter(p for _, p in pairs)
    return {
        "condition": cond,
        "n": len(pairs),
        "accuracy": sum(1 for g, p in pairs if g == p) / len(pairs) if pairs else 0,
        "macro_f1": macro_f1(pairs),
        "abstention": preds.get("NOT_ENOUGH_INFO", 0) / len(pairs) if pairs else 0,
        "mean_chars": round(statistics.mean([r["chars"][cond] for r in rows]), 1) if rows else 0,
        "mean_enriched": round(statistics.mean([r["n_enriched"][cond] for r in rows]), 2) if rows else 0,
        "claims_with_zero_enriched": sum(1 for r in rows if r["n_enriched"][cond] == 0),
        "per_class_recall": {
            cls: (round(sum(1 for g, p in pairs if g == cls and p == cls)
                        / sum(1 for g, _ in pairs if g == cls), 3)
                  if sum(1 for g, _ in pairs if g == cls) else None)
            for cls in CLASSES
        },
    }


def paired(rows: List[Dict], a: str, b: str) -> Dict:
    """McNemar, a vs b, on identical claims."""
    ca = [r["gold"] == r["preds"][a] for r in rows]
    cb = [r["gold"] == r["preds"][b] for r in rows]
    b_only, a_only, p = mcnemar(cb, ca)
    return {"a": a, "b": b, "a_only_right": a_only, "b_only_right": b_only, "p": p}


async def main_async(args) -> int:
    live = json.load(open(os.path.join(
        _ROOT, "results", "evidence_retrieval", "live_loop_dev.json")))
    by_id = {c.claim_id: c for c in
             evaluable(load_split(os.path.join(args.data_dir, f"{args.split}.json")))}

    cfg = get_config()
    search = NoLiveSearch(cfg.SEARCH_CACHE_DIR)
    llm = get_default_llm_client(use_dummy_if_missing_key=False)
    # One fetcher per budget, all sharing the page cache so pages are read, not refetched.
    fetchers = {
        name: ContentFetcher(cache_dir=os.path.join(_ROOT, ".cache", "pages"),
                             max_chars=budget)
        for name, budget in BUDGETS.items()
    }

    print(f"{'=' * 94}\nVOLUME vs QUALITY — is the full-text gain more text or better text?"
          f"\n{'=' * 94}")
    print(f"budgets: {BUDGETS}   head-truncation control at {HEAD_TRUNC} chars")
    print("replayed from cache, 0 search quota\n")

    records = [r for r in live["per_claim"] if LABEL_MAP.get(r["gold_label"])]
    if args.limit:
        records = records[: args.limit]

    bundles: List[Dict] = []
    for rec in records:
        claim = by_id.get(rec["claim_id"])
        if not claim:
            continue
        b = await build_variants(rec, claim, llm, search, fetchers)
        if b:
            bundles.append(b)
    if not bundles:
        print("no claims scorable", file=sys.stderr)
        return 1

    print(f"built evidence variants for {len(bundles)} claims  |  "
          f"cache misses blocked: {search.misses_blocked}  |  "
          f"pages fetched: {sum(f.fetched for f in fetchers.values())}, "
          f"failed: {sum(f.failed for f in fetchers.values())}")

    # ---- score every condition, args.repeat times, then majority-vote ----
    # One agent for the whole run so its failure counters aggregate; see score_once.
    verdict_agent = ReasoningAndVerdictAgent(llm=llm, record_decisions=True)
    runs: List[Dict[str, Dict[str, str]]] = []
    for attempt in range(args.repeat):
        preds_this_run = {}
        for b in bundles:
            preds_this_run[b["claim_id"]] = await score_once(b, verdict_agent)
        runs.append(preds_this_run)

        # Abort on a failing LLM rather than reporting its error path as data. The
        # agent turns any exception into NOT_ENOUGH_INFO, so an exhausted API quota
        # or a dead key yields a complete, plausible-looking table of 100% abstention
        # and 0.000 accuracy. That is the fake-green failure this project has already
        # been bitten by (commit c60eff2), so it is checked rather than trusted.
        if verdict_agent.llm_errors:
            expected = len(bundles) * len(CONDITIONS) * (attempt + 1)
            print(f"\nABORTING: {verdict_agent.llm_errors} of {expected} verdict calls "
                  f"failed at the LLM.", file=sys.stderr)
            print("Every failed call is coerced to NOT_ENOUGH_INFO, so any summary "
                  "computed now would be an artifact of the error path, not a "
                  "measurement. No results file written.", file=sys.stderr)
            print(f"agent counters: {verdict_agent.stats()}", file=sys.stderr)
            return 1

        if args.repeat > 1:
            accs = {
                c: sum(1 for b in bundles
                       if b["gold"] == preds_this_run[b["claim_id"]][c]) / len(bundles)
                for c in CONDITIONS
            }
            print(f"  run {attempt + 1}/{args.repeat}: " +
                  "  ".join(f"{c}={accs[c]:.3f}" for c in CONDITIONS))

    variance = None
    if args.repeat > 1:
        variance = {"runs": args.repeat, "per_run_accuracy": {}, "spread": {},
                    "unstable_claims": {}}
        print(f"\nrun-to-run variance over {args.repeat} runs:")
        for c in CONDITIONS:
            per_run = [sum(1 for b in bundles if b["gold"] == r[b["claim_id"]][c]) / len(bundles)
                       for r in runs]
            unstable = sum(1 for b in bundles
                           if len({r[b["claim_id"]][c] for r in runs}) > 1)
            variance["per_run_accuracy"][c] = [round(a, 4) for a in per_run]
            variance["spread"][c] = round(max(per_run) - min(per_run), 4)
            variance["unstable_claims"][c] = unstable
            print(f"  {c:>9}: per-run {[round(a, 3) for a in per_run]}  "
                  f"spread {variance['spread'][c]:.3f}  unstable {unstable}/{len(bundles)}")
        print("  -> figures below use the MAJORITY-VOTE label per claim.")

    rows = []
    for b in bundles:
        voted = {c: Counter(r[b["claim_id"]][c] for r in runs).most_common(1)[0][0]
                 for c in CONDITIONS}
        rows.append({k: b[k] for k in
                     ("claim_id", "claim", "gold", "retrieved_fact_check", "chars", "n_enriched")}
                    | {"preds": voted})

    gold_counts = Counter(r["gold"] for r in rows)
    majority = max(gold_counts.values()) / len(rows)
    summaries = [summarise(rows, c) for c in CONDITIONS]

    print(f"\n{'=' * 94}\nRESULTS — n={len(rows)}\n{'=' * 94}")
    print(f"{'condition':>10} {'chars':>7} {'enrich':>7} {'0-enr':>6} "
          f"{'accuracy':>9} {'macroF1':>8} {'abstain':>8}")
    for s in summaries:
        print(f"{s['condition']:>10} {s['mean_chars']:>7.0f} {s['mean_enriched']:>7.2f} "
              f"{s['claims_with_zero_enriched']:>6} {s['accuracy']:>9.3f} "
              f"{s['macro_f1']:>8.3f} {s['abstention']:>7.1%}")
    print(f"{'majority':>10} {'':>7} {'':>7} {'':>6} {majority:>9.3f}")
    print(f"\n  for reference, measured on these same claims (FINDINGS.md L.1):")
    print(f"    oracle gold evidence  ~246 chars  accuracy 0.747  macroF1 0.641")

    print(f"\n{'=' * 94}\nPAIRED TESTS (McNemar, identical claims)\n{'=' * 94}")
    tests = []
    for a, b in (("sel250", "snippet"), ("full", "sel250"), ("sel600", "sel250"),
                 ("full", "snippet"), ("sel250", "head250")):
        t = paired(rows, a, b)
        tests.append(t)
        sig = "n.s." if (t["p"] is None or t["p"] >= 0.05) else "SIGNIFICANT"
        pstr = "n/a" if t["p"] is None else f"{t['p']:.4f}"
        print(f"  {a:>8} vs {b:<9}: {a}-only={t['a_only_right']:>2}  "
              f"{b}-only={t['b_only_right']:>2}  p={pstr}  {sig}")

    acc = {s["condition"]: s["accuracy"] for s in summaries}
    print(f"\n{'=' * 94}\nTHE INFERENCE\n{'=' * 94}")
    span = acc["full"] - acc["snippet"]
    if abs(span) < 1e-9:
        print("  full and snippet tie here; the §L.4 effect did not reproduce — stop and")
        print("  reconcile with FINDINGS.md L.4 before reading anything below.")
    else:
        by_cond = {s["condition"]: s for s in summaries}
        print(f"  snippet {acc['snippet']:.3f}  ->  head250 {acc['head250']:.3f}  ->  "
              f"sel600 {acc['sel600']:.3f}  ->  full {acc['full']:.3f}")
        # head250 is the clean volume contrast; sel250's guard gap is reported beside it.
        recovered = (acc["head250"] - acc["snippet"]) / span
        print(f"\n  head250 recovers {recovered:+.0%} of the snippet->full gain at "
              f"{by_cond['head250']['mean_chars']:.0f} chars "
              f"({by_cond['head250']['mean_chars'] / max(by_cond['full']['mean_chars'], 1):.0%} "
              f"of full's volume), with every document carrying article text.")
        print("  >=~80% recovered -> BETTER TEXT dominates; <=~20% -> MORE TEXT dominates;")
        print("  in between -> both contribute, and sel600 says where it saturates.")
        print(f"\n  sel250 {acc['sel250']:.3f} at {by_cond['sel250']['mean_chars']:.0f} chars, "
              f"{by_cond['sel250']['mean_enriched']:.2f}/3 enriched, "
              f"{by_cond['sel250']['claims_with_zero_enriched']} claims unenriched — a hybrid "
              f"of prose and snippets (see module docstring), so")
        print(f"  sel250 vs head250 ({acc['sel250'] - acc['head250']:+.3f}) reads as "
              f"'does relevance selection help at this budget', not as a volume result.")

    out = os.path.join(_HERE, f"volume_vs_quality_{args.split}.json")
    with open(out, "w") as f:
        json.dump({
            "split": args.split,
            "question": "Is the live full-text advantage MORE text or BETTER text? "
                        "(FINDINGS.md L.6 item 1)",
            "design": "Retrieval, document choice and selection mechanism held constant; "
                      "only the character budget given to select_passages varies. "
                      "Evidence variants built once per claim and reused across scoring "
                      "runs, so repeats vary only the verdict call.",
            "budgets": BUDGETS, "head_truncation_chars": HEAD_TRUNC,
            "quota": "0 search queries — queries replayed from .cache/search, pages from "
                     ".cache/pages",
            "claims_scored": len(rows),
            "majority_baseline": majority,
            "oracle_reference": {"chars": 246, "accuracy": 0.747, "macro_f1": 0.641,
                                 "source": "FINDINGS.md L.1, same claims"},
            "enrichment_confound_note":
                "ContentFetcher.enrich keeps the original snippet when selected passages "
                "are shorter than it (content_fetch.py:196), so a tight budget can leave "
                "a claim unenriched. claims_with_zero_enriched records this per condition.",
            "run_to_run_variance": variance,
            "verdict_agent_stats": verdict_agent.stats(),
            "summaries": summaries, "paired_tests": tests, "per_claim": rows,
        }, f, indent=2)
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--data-dir", default=default_data_dir())
    p.add_argument("--limit", type=int, default=None,
                   help="score only the first N claims (smoke test)")
    p.add_argument("--repeat", type=int, default=1,
                   help="score every condition this many times and majority-vote; "
                        "1 run is not a measurement (FINDINGS.md L.5)")
    sys.exit(asyncio.run(main_async(p.parse_args())))
