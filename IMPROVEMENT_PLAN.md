# Fact-Checking System — Improvement Plan (v2)

**Version 2, 2026-09-26.** Supersedes `docs/archive/IMPROVEMENT_PLAN_v1_2025.md`,
which is kept unchanged as a historical record.

## Why this was rewritten

Version 1 diagnosed a verdict-distribution problem, proposed four changes, and
recorded expected outcomes. All four were implemented. **None were ever measured.**
When they finally were — against the AVeriTeC benchmark, 136 scored claims — the
central prediction turned out to be wrong in both direction and mechanism:

| v1 prediction | measured |
|---|---|
| `NOT_ENOUGH_INFO` falls 70% → 30–40% | **45.6%** on retrieved evidence, **27.9%** even on gold evidence |
| `REFUTES` rises 5% → 30–40% | **44%** predicted against **71%** gold — the system *under*-refutes |
| Confidence thresholds prevent over-confident verdicts | **Fired 0 of 150 times.** Unreachable, now removed |

The lesson is recorded here deliberately: v1's four priorities were marked
"✅ Complete" and "Ready for Testing" in `CHANGES_IMPLEMENTED.md`, and the testing
step never happened. Predictions then propagated into
`ACADEMIC_DOCUMENTATION.md` §6.3 as "Expected Outcomes" and were read thereafter
as results.

**Every claim in this version cites a measurement or is labelled untested.**

---

## 1. Status of the v1 priorities

### 1.1 Verdict prompt with explicit refutation guidance — SHIPPED, effect unclear
`reasoning_and_verdict.py`. The prompt makes `REFUTES` reachable on "ANY" evidence
and a "MUST", while gating `SUPPORTS` behind "Only … clearly confirms".

Measured: all 14 missed gold-`SUPPORTS` claims are the model declining to confirm,
with no post-processing involved (`FINDINGS.md` §2). A symmetric rewrite was tested
and **rejected** — it raised `SUPPORTS` recall (0.562 → 0.719 oracle) but cost more
`REFUTES` than it gained, leaving abstention unchanged (p=1.0, p=0.45).

**Status: retained, not because it is right but because no tested alternative is
better.** The asymmetry appears to be load-bearing for `REFUTES` recall.

### 1.2 Refutation-focused search queries — SHIPPED, carries a validity risk
`retrieval.py` appends `"{claim} false"` / `"{claim} debunked"`. This is close to
an optimal query for surfacing fact-checking sites, which risks the system
reproducing a fact-checker's conclusion rather than verifying the claim.

Mitigation shipped: fact-check leakage is now **measured** on every run, and
`EXCLUDE_DOMAINS` can filter it. Measured leakage did **not** increase when the
retrieval loop was made to iterate (p=0.157).

**Status: retained, now instrumented.**

### 1.3 Evidence selection prioritising contradictions — SHIPPED, recalibrated
`evidence_selection.py`. The boost was `+0.3 + 0.1 × matches` on a base that was
**always the constant 0.5**, because retrieval never set a score. Now that
retrieval produces real relevance scores spanning 0–1, an unbounded boost would
swamp them — 15 keyword matches would have added +1.8.

**Status: retained, capped and saturating (`REFUTATION_BOOST = 0.25`).**

### 1.4 Confidence thresholds — REMOVED, never had any effect
Demoted a `SUPPORTS` below 0.5 to `NOT_ENOUGH_INFO`; kept a `REFUTES` below 0.4.

Measured: **0 firings in 150 decisions.** The model emits confidences only in
`{0.8, 0.9, 0.95, 1.0}`, so both thresholds were unreachable. The rule never
affected a single verdict.

**Status: removed.** Replaced by a warning log if a low confidence ever appears.
This is a clarity change and is **not** an improvement.

---

## 2. What measurement established instead

Full evidence: `results/evidence_retrieval/RESULTS.md`, `results/verdict/FINDINGS.md`.

1. **Evidence depth beats evidence breadth.** Full-text enrichment raised verdict
   accuracy 0.559 → 0.640 (McNemar p=0.043). Widening the candidate pool improved
   retrieval recall to the best of any condition and made verdicts *worse*.
   `FULL_TEXT_TOP_K=3` is validated; beyond ~3 documents the gain saturates.
2. **The retrieval loop was a no-op that wasted quota.** It re-sent an identical
   claim each round, so URL dedup guaranteed round 2 added nothing after spending
   a full round of searches. Now repaired — though at matched retrieval volume it
   is statistically indistinguishable from a larger single pass.
3. **The verdict stage is not the tractable bottleneck.** It over-abstains at
   27.9% even on gold evidence, and three prompt-level interventions failed to
   move it. Supplying the fact-checker's own justification is worth +0.132
   accuracy (p=0.0039 on non-leaking cases), but the model **cannot generate that
   bridge itself** — attempting to made everything worse at 2× cost. The
   justification helps because it carries information *absent from the evidence*.
4. **Confidence is uninformative.** ECE 0.202; 132 of 136 predictions fall in one
   reliability bucket. Nothing downstream reads it.

---

## 3. Current priorities

### P1 — Replace the search backend (HARD DEADLINE)
Google's Custom Search JSON API is **closed to new customers and sunsets
2027-01-01**. The `SearchClient` interface, disk cache and offline doubles are
built and tested; what remains is choosing a provider (Brave / Serper / Tavily)
and writing one implementation. **This is the only item with an external clock,
and the pipeline stops retrieving when it passes.**

### P2 — Question decomposition (retrieval-side)
AVeriTeC's task design is `claim → questions → answers → verdict`; this pipeline
goes `claim → search → snippets → verdict`, skipping decomposition entirely. The
measured evidence gap (§2.3) points here. **Untested** — the largest unexplored
lever, and explicitly retrieval-side, not verdict-side.

### P3 — Citation grounding (Stage 4 prerequisite)
`used_evidence_ids` currently holds the snippets *shown* to the model, not those
it used; the prompt contains no IDs, so the model cannot cite. Explanations cannot
be grounded until this is real. Requires a prompt change and its own paired
measurement.

### P4 — Explanation faithfulness (Stage 4)
`explanation.py` narrates an already-fixed verdict with no citation grounding, no
faithfulness check, and no verification that it agrees with the verdict label.
Never evaluated.

### ~~P5 — Test the retrieval loop live~~ — **done, and it reframed the priorities**
The closed corpus could not expose sources a reformulated query would newly reach,
which is the loop's entire rationale. Measured live on 41 claims
(`results/evidence_retrieval/RESULTS.md` §11): the loop **does** reach new domains —
**93% of second rounds add at least one, replicated across five batches** (n=100) — and
it retrieves fact-checking pages far less often than round 1 (4 against 49).
**Keep it enabled.**

Two consequences, both of which outrank the items above:

### P5a — Raise the second-round trigger rate *(new top retrieval priority)*
The loop fires on only **41% of claims** (33, 31, 46, 46, 55 across the five batches —
an unexplained upward trend). When it fires it reaches better sources 93% of the time. So the binding constraint is not the loop
but the **evidence evaluator's sufficiency gate**, which decides whether round 1 was
enough — and nothing has ever measured that gate. This is the cheapest remaining
retrieval lever and needs no new benchmark.

### P5b — Full-text enrichment on live evidence is the biggest measured win
`results/verdict/FINDINGS.md` §L — **final, n=87 scorable of 100 collected**, majority
vote over 3 scoring runs:

| condition | **macro-F1** | accuracy | abstention |
|---|---|---|---|
| closed corpus | 0.537 | 0.621 | — |
| live snippets | 0.550 | 0.678 | 24.1% |
| **live + full text** | 0.620 | **0.828** | **9.2%** |
| **oracle gold evidence** | **0.641** | 0.747 | — |
| *always-REFUTES (trivial)* | *0.285* | *0.747* | — |
| *stratified-random (trivial)* | *0.331* | *0.599* | — |

**Read macro-F1, not accuracy.** On a 75%-`Refuted` sample no configuration beats a
constant predictor on accuracy (p=0.30–1.00, §L.8); on macro-F1 every one clears every
trivial baseline (p≤0.0004). The "+0.081 over the majority baseline" framing used
earlier was an untested point estimate and is withdrawn.

Enrichment is worth **+0.150 accuracy, +0.070 macro-F1** (paired 17:4, p=0.0072), cuts
abstention by nearly two-thirds, and is **strongest where leakage is absent**.
**`FULL_TEXT_TOP_K=3` should stay on.**

Three results that reframe the project's priorities:

* **Live full-text retrieval reaches gold-evidence quality**, and gold evidence is not
  a useful ceiling. The oracle **ties the majority baseline exactly** (0.747); live full
  text is 0.081 above it but not separably so (17:10, p=0.248). The system does not need
  the benchmark's annotations to reach benchmark-level verdict quality.
* **The closed corpus understates live quality**, established across five samples
  (23:5, **p=0.00091**). Every closed-corpus-based conclusion in this project is a lower
  bound, and §L.5 puts **±0.05** on any single-run closed-corpus figure.
* **Fact-check leakage masks the enrichment effect rather than creating it.** The gain
  is significant on the 51 claims with *no* fact-checker retrieved (12:1, p=0.0034) and
  absent on the 36 with one (5:3, p=0.73). The full-text leakage advantage has gone
  monotonically negative across samples: +0.196 → +0.033 → −0.049 → **−0.085**. An n=35
  reading said the opposite and is withdrawn.

For the record, this priority reversed twice as the sample grew: an n=35 reading had
enrichment "not replicating live" (p=1.000) and Stage 3 beating no baseline at all.
Both were 3:2-discordant-pair artifacts.

### P5c — Stage 3 measurement is not reproducible *(methodological)*
The verdict call runs at **temperature 0.2 and is not cached**, so re-scoring identical
claims changes 2–4% of labels. At n=76, three runs per condition:

| condition | spread | unstable labels | variance sources |
|---|---|---|---|
| live snippets / full text | 0.000–0.011 | 0–1 / 87 | verdict call |
| oracle gold | 0.011 | 2 / 87 | verdict call |
| **closed corpus** | 0.011 | **10 / 87** | verdict **+ retrieval** |

**The closed corpus churns 5–10× more labels than the live conditions**, because query
generation at temperature 0.3 means each run retrieves a different document set — a
prediction written into the harness before the run and confirmed by it.

**Report the unstable-label count, not the spread.** At n=76 the closed corpus had
spread 0.053 with 7 unstable labels; at n=87 it has spread 0.011 with **10** — more
churn, less visible movement, because flips cancelled. Spread alone would have made the
larger run look four times more stable while its labels were less so.

At n=55 this instability moved a paired p-value across 0.05 on identical data (0.012,
0.006, 0.065); at n=76 and n=87 the live conditions barely move, so **larger samples buy
reproducibility as well as power**.

Both `live_evidence_verdict.py` and `same_claim_baselines.py` now take `--repeat N` and
report per-run accuracy, spread, unstable-label counts and a majority-vote label.

**Remaining:** re-check pre-2026-10-08 Stage 3 findings with near-balanced discordant
counts, closed-corpus-based ones first. One-sided results such as §S.3 (0/9, 0/13) are
robust.

### ~~P5d — Volume or quality?~~ — **answered 2026-12-06: volume**
`results/verdict/FINDINGS.md` §L.7, n=87, 5 budgets × 3 scoring runs, 0 search quota:

| condition | chars | accuracy | macro-F1 | abstention |
|---|---|---|---|---|
| snippet | 157 | 0.667 | 0.543 | 25.3% |
| sel250 | 184 | 0.678 | 0.564 | 25.3% |
| head250 | 199 | 0.678 | 0.546 | 26.4% |
| sel600 | 332 | 0.736 | **0.600** | 21.8% |
| **full** | 1,535 | **0.805** | 0.598 | **11.5%** |
| majority baseline | — | 0.747 | — | — |

**199 characters of real article prose is indistinguishable from a 157-character Google
snippet** (7:6, p=1.000). Volume is what matters (full vs sel250, 14:3, p=0.0127).
Relevance selection adds nothing at a tight budget either (sel250 vs head250, 6:6,
p=1.000) — `select_passages` pays off only when there is budget to choose within.

Three consequences for configuration and for the write-up:

* **`MAX_SOURCE_CHARS` depends on the target metric.** Accuracy had not saturated at
  1,535 chars; **macro-F1 saturates at ~330** (0.600 at sel600 vs 0.598 at full). Beyond
  ~330 chars the accuracy gain is bought by abstaining less than the evidence warrants —
  `NOT_ENOUGH_INFO` recall falls 0.60 → 0.20. Optimising accuracy and optimising balanced
  performance give different settings.
* **The mechanism is abstention, but not merely prior-matching.** Abstention falls
  25.3% → 11.5% on a 65/87 `REFUTES` sample, yet `SUPPORTS` recall rises 0.588 → 0.765
  and `REFUTES` 0.692 → 0.862 by similar margins. Volume converts abstentions into
  correct verdicts in both substantive classes.
* **P5b's gold-evidence claim needs its volume stated.** At the oracle's own ~246
  characters live prose scores 0.678 against the oracle's 0.747. Per character, gold
  answers are the better evidence; live retrieval wins by supplying ~6× more text.

**Open from this:** `same_claim_baselines.py` saves aggregates, not per-claim predictions,
so the oracle comparison in §L.7 is descriptive and cannot be paired-tested. Saving them
would fix that cheaply.

---

## 4. Practices adopted after v1

Recorded because v1's failure mode was methodological, not technical:

- **Measure before changing.** Stage 3 began with diagnosis and refuted its own
  pre-registered hypothesis before any code was touched.
- **Paired comparisons.** Same claims, same evidence, one variable. Several early
  findings evaporated once volume was controlled for.
- **Report the majority-class baseline AND test against it.** §L.8 is the cautionary
  case: §L quoted a 0.747 majority baseline for two months without ever running a paired
  test against it, and when finally tested the headline claim did not hold.
- **Always report the majority-class baseline.** 71% of AVeriTeC dev is `Refuted`,
  so a constant predictor scores 0.706 — above this system's verdict accuracy on
  retrieved evidence.
- **Prefer macro-F1 under class imbalance**, and report both.
- **Withdraw findings in place.** Five claims have been retracted with their
  reasoning left visible rather than edited away — most recently the n=13
  live-evidence result (`FINDINGS.md` §L), which tripling the sample dissolved.
- **Treat a small-sample result as a hypothesis, and go back and test it.** §L
  reported p=0.031 at n=13 and recommended a larger run; the larger run returned
  p=0.180. The practice that caught it was re-measuring the baselines on the *same*
  claims rather than comparing across samples — and the check that was supposed to
  catch it at n=13 (confirming the sample wasn't unusually easy) gave the wrong
  answer, because 13 claims cannot establish representativeness either.
- **Label untested changes as untested**, and never report the removal of dead
  code as an improvement.

---

**Status:** measurement-driven. Stages 1–3 complete; Stage 4 not started.
**Evidence:** `results/claim_detection/`, `results/evidence_retrieval/`,
`results/verdict/`.
