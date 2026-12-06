# Stage 3 Phase A — Verdict Stage Diagnosis

**Date:** 2026-09-26
**Condition:** ORACLE — AVeriTeC gold evidence fed straight to the verdict stage,
so retrieval quality is removed and everything here belongs to Stage 3.
**Scope:** 150 claims, 136 scored (14 `Conflicting Evidence/Cherrypicking`
excluded — no system equivalent).
**Code state:** instrumentation only. Verdicts are unchanged; 11 tests in
`tests/test_stage3_verdict.py` pin that, including one that deliberately confirms
the known JSON-regex defect is still present.

---

## 1. The pre-registered hypothesis is refuted

`results/evidence_retrieval/RESULTS.md` §8.4 attributed the `SUPPORTS` deficit to
the asymmetric rule at `reasoning_and_verdict.py:85-96`, which demotes a
low-confidence `SUPPORTS` to `NOT_ENOUGH_INFO` while keeping a low-confidence
`REFUTES`. §11 pre-registered the test: disable it and re-measure.

**The rule never fires.**

| counter | value |
|---|---|
| decisions | 150 |
| **SUPPORTS demoted (confidence < 0.5)** | **0** |
| REFUTES low-confidence noted (< 0.4) | 0 |
| raw confidence below 0.5 | **0 / 136** |
| raw confidence below 0.4 | **0 / 136** |

The reason is that the model emits only **four distinct confidence values —
0.8, 0.9, 0.95, 1.0** — with a minimum of 0.800. The thresholds at 0.5 and 0.4
are **unreachable**. Those rules are dead code and have been since they were
added.

**§8.4 is withdrawn.** The demotion rule cannot explain the `SUPPORTS` deficit,
and `IMPROVEMENT_PLAN` Priority 2.2 has never had any effect on any verdict.

## 2. Where SUPPORTS is actually lost: the model itself

Of 32 gold-`Supported` claims, 18 correct and **14 missed**:

| | count |
|---|---|
| predicted `NOT_ENOUGH_INFO` | 12 |
| predicted `REFUTES` | 2 |
| **the model's own raw answer, before any rule** | **identical — 12 / 2** |
| a threshold rule rewrote the answer | **0** |

Attribution is unambiguous: **14 of 14 misses are the model never saying
`SUPPORTS` in the first place.** No post-processing is involved.

This points at the prompt (`reasoning_and_verdict.py:38-42`), whose evidential
bars are asymmetric:

> `- If ANY evidence clearly shows the claim is FALSE or INCORRECT, you MUST return "REFUTES"`
> `- Only return "SUPPORTS" if evidence clearly confirms the claim is true`

`REFUTES` is reachable on *any* evidence and is a **MUST**; `SUPPORTS` is gated by
**Only** and requires evidence that **clearly confirms**. A third line —
*"Be decisive: if evidence contradicts the claim, return REFUTES even if
confidence is moderate"* — lowers the bar for `REFUTES` again with no counterpart.

## 3. Over-abstention is 89% of all errors

Confusion matrix (oracle evidence):

| gold ↓ / predicted → | SUPPORTS | REFUTES | NOT_ENOUGH_INFO | total |
|---|---|---|---|---|
| SUPPORTS | **18** | 2 | **12** | 32 |
| REFUTES | 2 | **73** | **21** | 96 |
| NOT_ENOUGH_INFO | 0 | 0 | **8** | 8 |
| total | 20 | 75 | 41 | 136 |

- **33 false `NOT_ENOUGH_INFO`** out of **37 total errors — 89%.** The system's
  dominant failure is declining to answer when handed gold-standard evidence.
- It affects **both** classes, not just `SUPPORTS`: 12 of 32 `SUPPORTS` (38% of the
  class) and 21 of 96 `REFUTES` (22%). In absolute terms more `REFUTES` are lost.
- `NOT_ENOUGH_INFO` recall is **1.00** (8/8) — the system never misses a genuine
  abstention. It simply abstains 41 times when 8 were warranted.

This refines the §8.4 framing further: the problem is not specific to `SUPPORTS`.
It is a general reluctance to commit, which hits `SUPPORTS` proportionally hardest.

## 4. Confidence is uninformative and overconfident

| metric | value |
|---|---|
| mean confidence | 0.930 |
| accuracy | 0.728 |
| **overconfidence gap** | **+0.202** |
| **ECE** | **0.202** |
| Brier | 0.228 |
| values ever emitted | **{0.8, 0.9, 0.95, 1.0}** |

Reliability:

| bucket | n | mean confidence | accuracy |
|---|---|---|---|
| 0.8–0.9 | 4 | 0.800 | **0.000** |
| 0.9–1.0 | 132 | 0.934 | 0.750 |

132 of 136 predictions land in a single bucket, so confidence cannot discriminate
correct from incorrect. Every one of the four claims the model marked 0.800 was
wrong — suggestive of a usable signal at the low end, but n=4.

Nothing downstream reads `confidence` except display and the two dead threshold
rules, so this currently costs nothing — but it also means the system cannot
defer, rank, or flag uncertain verdicts.

## 5. The JSON-regex defect is latent, not active

**0 parse failures and 0 LLM errors in 150 decisions.** 0 label coercions, 0
missing confidence fields.

The `re.search(r'\{[^}]+\}', ...)` at `:66` genuinely cannot handle nested objects
or a `}` inside `reasoning` — proven by test — but on 150 real responses it never
failed. Replacing it is still correct defensively, and would be needed before
adding nested fields to the schema, but it is **not** a source of current error
and should be deprioritised.

## 6. One number that improves on the earlier report

Oracle accuracy **0.728 against the 0.706 majority baseline** — marginally above,
consistent with the 0.750 measured in §8 of the Stage 2 results (the difference is
temperature-0.2 nondeterminism). Macro-F1 **0.624**, well above the 0.276 a
constant `REFUTES` predictor achieves.

So with perfect evidence the stage does beat the prior — barely. The 0.272 gap to
a perfect verdict stage is dominated by the 33 unwarranted abstentions.

---

## Phase B target

The evidence redirects Phase B from thresholds to the **prompt**:

1. **B1 — prompt symmetry (do this).** Equalise the evidential bar for `SUPPORTS`
   and `REFUTES`, and remove the third "be decisive … return REFUTES" line that
   has no counterpart. All 14 `SUPPORTS` misses and the 33 false abstentions are
   attributable to model behaviour under this prompt.
2. **B2 — threshold rules (dead code).** Fires on 0 of 150 decisions. Remove for
   clarity, but expect **no** measurable effect. Do not report removal as an
   improvement.
3. **B3 — evidence IDs in the prompt.** Independent correctness issue:
   `used_evidence_ids` is set to "the first 10 snippets shown" (`:28`), not what
   the model cited, and the prompt asks it to "cite specific evidence" while
   providing no IDs to cite.
4. **B4 — calibration.** Confidence spans only [0.8, 1.0] in four values. Worth
   revisiting only if a use for it exists downstream.

Measurement for any B change: paired, same claims, same evidence, McNemar's exact
test, majority baseline always reported alongside — and both oracle and retrieved
conditions, since the oracle is the honest ceiling.

**Caveat to carry:** improving abstention may *lower* headline accuracy. With 71%
of gold claims `Refuted`, moving mass out of `NOT_ENOUGH_INFO` can cost accuracy
while improving macro-F1. Prefer macro-F1 and report both.

---

# Stage 3 Phase B1 — Prompt symmetry: tested and REJECTED

**Date:** 2026-09-26 · 150 claims, 136 scored, paired (same evidence per claim,
only the prompt varies) · McNemar exact test
**Data:** `prompt_comparison_b1_dev.json` — this section's figures come from the
first, two-arm run. A later three-arm run (adding synthesis) overwrote
`prompt_comparison_dev.json`, so that file holds the *second* run and its `direct`
arm differs slightly here from `original` (temperature-0.2 nondeterminism, not a
code change).

## B1.1 The result

| condition | variant | accuracy | macro-F1 | abstention | SUPPORTS | REFUTES |
|---|---|---|---|---|---|---|
| oracle | original | **0.735** | 0.629 | 29.4% | 0.562 | **0.771** |
| oracle | symmetric | 0.728 | 0.641 | 27.2% | **0.719** | 0.708 |
| retrieved | original | **0.544** | 0.457 | 47.1% | 0.312 | **0.604** |
| retrieved | symmetric | 0.515 | 0.478 | 48.5% | **0.500** | 0.500 |

**Not significant in either condition.** McNemar p=**1.0** (oracle, 9 vs 8
discordant pairs) and p=**0.45** (retrieved, 10 vs 6). Accuracy *fell* (−0.007,
−0.029); macro-F1 rose marginally (+0.012, +0.022), well inside noise.

**Recommendation: keep `prompt_variant="original"` as the default.** The symmetric
prompt is available and tested, but the evidence does not justify switching.

## B1.2 What actually happened: the asymmetry was load-bearing

The rewrite did exactly what it was designed to do on `SUPPORTS` — and paid for it
on `REFUTES`:

| condition | SUPPORTS gained | REFUTES lost | net |
|---|---|---|---|
| oracle | **+5** | **−6** | −1 |
| retrieved | **+6** | **−10** | −4 |

`SUPPORTS` recall improved substantially (0.562 → 0.719 oracle, +28% relative;
0.312 → 0.500 retrieved, +60%), confirming Phase A's diagnosis that the prompt
asymmetry was suppressing confirmations. But the *"If ANY evidence clearly shows
the claim is FALSE … you MUST return REFUTES"* instruction was **propping up
`REFUTES` recall**. Removing it cost more than the `SUPPORTS` fix gained.

This is precisely the failure mode flagged in advance: a gain in one decisive
class paid for by a loss in the other is not an improvement.

## B1.3 The primary target was not hit at all

B1's main goal was reducing the 89%-of-errors over-abstention. It did not:

| condition | abstention | false abstentions |
|---|---|---|
| oracle | 29.4% → 27.2% | 32 → 29 |
| retrieved | 47.1% → **48.5%** | 58 → **60** |

On retrieved evidence abstention got **worse**. The label-change breakdown shows
why: `REFUTES → NOT_ENOUGH_INFO` moved **7** claims (oracle) and **9**
(retrieved). When the model lost its licence to refute on any contradicting
evidence, it did **not** fall back to `SUPPORTS` — it fell back to abstaining.

The explicit instruction narrowing `NOT_ENOUGH_INFO` ("reserve it for evidence
that genuinely does not address the claim — not for evidence that is indirect,
partial, or merely implies the answer") had **no detectable effect**. The model
ignored it.

## B1.4 A weakness in my own experiment

The symmetric variant bundled **three** changes — equalised bars, removed the
one-sided decisiveness nudge, and narrowed `NOT_ENOUGH_INFO`. Because they moved
together, this run cannot attribute the outcome to any one of them. The
`SUPPORTS` gain and the `REFUTES` loss are most plausibly both from the first two,
and the third appears inert — but that is inference, not measurement. Isolating
them needs one variant per change.

## B1.5 What this rules out, and what is left

**Ruled out:** over-abstention is not caused by the prompt's asymmetric evidential
bars, and is not fixable by instructing the model to abstain less. Two different
prompt formulations produced ~the same abstention rate.

Remaining hypotheses, in order of my confidence:

1. **Evidence sufficiency is genuinely marginal.** Even the oracle supplies only
   ~2.0 short QA-style answers per claim (§9 of the Stage 2 results). Abstaining
   on that may be defensible behaviour rather than a defect — which would mean the
   0.272 gap to a perfect verdict stage is smaller than it looks.
2. **`NOT_ENOUGH_INFO` is an attractive safe default that prose cannot override.**
   Few-shot examples showing confident judgements on partial evidence would test
   this where instructions failed.
3. **Model capability.** `gpt-4.1-mini` may simply not adjudicate these claims
   well. Testing a stronger model would bound how much of the gap is addressable
   by prompting at all.

Hypothesis 1 is the cheapest to check and would reframe the whole Stage 3 target,
so it should come first.

---

# Stage 3 — Is the evidence genuinely marginal? YES, in inferential completeness

**Date:** 2026-09-26 · 150 claims, 136 scored · paired, gold evidence under three
framings, original prompt throughout · McNemar exact test
**Data:** `evidence_sufficiency_dev.json`. Figures below are from the second run,
which added the leakage split; an earlier run without it differed by ≤0.008 on
accuracy (temperature-0.2 nondeterminism, not a code change).

## S.1 A flaw in the earlier oracle — real, but immaterial

`error_propagation.gold_evidence` passed each annotated answer's **text only**,
discarding the QUESTION it answers. AVeriTeC evidence is question-answer pairs, and
an answer alone can be close to meaningless: *"It was first published on
Sccopertino"* means little without *"Where was the claim first published"*. So the
§8 "oracle" was never a true oracle.

Correcting it changes nothing significant:

| condition | accuracy | macro-F1 | abstention | SUPPORTS | REFUTES |
|---|---|---|---|---|---|
| answer_only | 0.721 | **0.614** | 30.9% | **0.531** | 0.760 |
| question_answer | 0.743 | 0.604 | 25.0% | 0.469 | **0.823** |

McNemar p=**0.58**. Accuracy +0.022, but macro-F1 *fell* and the classes traded
again (`SUPPORTS` −0.06, `REFUTES` +0.06). The harness flaw was genuine and worth
fixing, but it was not the cause of over-abstention.

## S.2 Supplying the fact-checker's justification transforms performance

| condition | chars | accuracy | macro-F1 | abstention | false abstentions |
|---|---|---|---|---|---|
| question_answer | 662 | 0.743 | 0.604 | 25.0% | 27 |
| **plus_justification** | 788 | **0.904** | **0.802** | **13.2%** | **10** |

22 claims correct **only** with the justification, 0 the other way, p≈0.

Note the size of the input barely changed (662 → 788 characters). This is not a
volume effect — §7 and §8.1 already showed more evidence does not help. It is the
*kind* of content.

## S.3 The gain is not just leakage — controlled and confirmed

**50% of justifications state the verdict outright** ("…so the claim is refuted"),
so condition C is partly "being told the answer". Splitting on that:

| subset | n | question_answer | +justification | delta | McNemar | p |
|---|---|---|---|---|---|---|
| leaky (verdict named) | 68 | 0.706 | 0.897 | **+0.191** | 0 / 13 | 0.00024 |
| **clean (verdict NOT named)** | **68** | 0.779 | **0.912** | **+0.132** | **0 / 9** | **0.0039** |

**The gain survives on non-leaking justifications: +0.132, p=0.0039**, with 9
claims right only with the justification and 0 the other way. Leakage inflates the
effect (+0.191 vs +0.132) but does not create it.

*Caveat:* the leak detector is a keyword heuristic, so some "clean" justifications
may still hint at the direction without using a flagged word. +0.132 is therefore
best read as a strong lower-bound-ish estimate of the reasoning benefit, not an
exact figure. And condition C remains unusable as a system configuration — no
fact-checker justification exists at inference time.

## S.4 What this means: the pipeline is missing an inferential step

The QA evidence supplies **facts**; it does not supply the **bridge** from those
facts to a verdict. The justification supplies the bridge, and doing so is worth
~0.13 accuracy and roughly halves abstention — even when it does not name the
verdict.

So the over-abstention documented in Phase A §3 is **substantially a reasonable
response to inferentially incomplete evidence**, not simply a defect. That
reframes the Stage 3 target, and it explains why B1 failed: the missing ingredient
is not an instruction, so no prompt wording could supply it.

It also exposes an architectural gap. AVeriTeC's task design is:

    claim -> questions -> answers -> justification -> verdict

This pipeline is:

    claim -> search -> snippets -> verdict

There is no question-decomposition step and no reasoning-synthesis step. The
benchmark's own structure asserts both are needed, and this experiment quantifies
what the second one is worth.

## S.5 Recommended next direction

**Add an explicit reasoning step between evidence and verdict** — have the model
first derive, from the retrieved evidence alone, what the evidence establishes
about the claim, then judge on that. This is a legitimate, self-contained change
(no gold data at inference), and it targets the gap this experiment measured
rather than the ones B1 ruled out.

A question-decomposition step (claim -> sub-questions -> per-question answers from
evidence) is the fuller version and matches the benchmark's design, but it is a
larger change and should follow, not precede, the cheaper synthesis test.

Revised ranking of the Phase A/B leftovers:

1. **Evidence-to-verdict reasoning synthesis** — measured motivation, cheap to test.
2. **B3 `used_evidence_ids` correctness** — independent real bug.
3. **Few-shot examples** — still untested, but S.4 suggests the deficit is
   inferential rather than format-related, so expectations should be lower.
4. **B2 remove dead threshold code** — clarity only, 0/150 firings.
5. **Stronger model** — bounds what prompting can achieve at all.

---

# Stage 3 — Reasoning synthesis: tested and REJECTED

**Date:** 2026-09-26 · 150 claims, 136 scored · three arms, paired, same evidence
per claim · McNemar exact test

Motivated by §S.2-S.4: supplying the fact-checker's justification — the
inferential bridge from facts to verdict — was worth +0.132 accuracy (p=0.0039)
even when it never named the verdict. `reasoning_mode="synthesis"` adds a first
LLM call that tries to derive that bridge **from the evidence alone**, then judges
using it.

## R.1 It made things worse, in both conditions

| condition | arm | accuracy | macro-F1 | abstention | SUPPORTS | calls |
|---|---|---|---|---|---|---|
| oracle | direct | **0.728** | 0.618 | 30.1% | 0.531 | 150 |
| oracle | symmetric | **0.735** | **0.643** | **26.5%** | **0.688** | 150 |
| oracle | **synthesis** | **0.669** | **0.556** | **37.5%** | **0.406** | **300** |
| retrieved | direct | **0.544** | 0.470 | 48.5% | 0.344 | 150 |
| retrieved | symmetric | **0.544** | **0.496** | **47.1%** | **0.469** | 150 |
| retrieved | **synthesis** | 0.529 | **0.426** | **50.0%** | **0.219** | **300** |

Synthesis is worse on **every metric in both conditions**, at **2x the LLM calls**.
Oracle: accuracy −0.059, macro-F1 −0.062 (McNemar 13/5, p=0.096). Retrieved:
−0.015, −0.044 (p=0.81). Neither reaches significance, but the direction is
consistent and the cost is certain, so there is no case for adopting it.

`SUPPORTS` recall was hit hardest: 0.531 → 0.406 (oracle) and 0.344 → 0.219
(retrieved).

## R.2 The mechanism is the one predicted in advance

The synthesis prompt asks, among other things, what the claim asserts **that the
evidence does not address**. Making gaps explicit appears to make the model more
willing to abstain. Label changes under synthesis (oracle):

    REFUTES  -> NOT_ENOUGH_INFO   8
    SUPPORTS -> NOT_ENOUGH_INFO   5

**13 decisions converted into abstentions**, against 3 abstentions converted into
decisions. An own-goal: the step intended to reduce abstention increased it.

## R.3 The important inference

Having the inferential bridge is worth +0.132 (§S.3). **Generating it from the
same evidence is worth −0.059.** Those are not in tension — together they say
something sharper than either alone:

> The fact-checker's justification helps because it contains information that is
> **not present in the evidence**, not because it is better-organised reasoning
> over the same facts.

This bounds Stage 3 firmly. The verdict stage cannot be repaired by reasoning
harder over what it currently receives. Three prompt-level interventions have now
been tested — symmetry, narrowed abstention, explicit synthesis — and none moved
the needle. The remaining levers are **more or better evidence**, or **external
knowledge**, neither of which lives in Stage 3.

It also revises §S.5, which recommended exactly this experiment: the recommendation
was reasonable from the evidence available, and the experiment disconfirmed it.
Question decomposition (claim → sub-questions → per-question retrieval) remains
untested and is now the more plausible reading of the AVeriTeC gap — but note it
is a **retrieval-side** change, not a verdict-side one.

## R.4 Where symmetric stands after two runs

| run | condition | macro-F1 delta vs direct | p |
|---|---|---|---|
| first | oracle | +0.012 | 1.0 |
| first | retrieved | +0.022 | 0.45 |
| second | oracle | +0.026 | 1.0 |
| second | retrieved | +0.026 | 1.0 |

Consistently positive on macro-F1 across four independent measurements, never
significant, and accuracy-neutral. The `SUPPORTS`/`REFUTES` trade seen in B1
persists. **Still not adopted** — but the consistency is worth noting if a larger
sample is ever run.

## R.5 Stage 3 conclusion

The verdict stage is **not the tractable bottleneck it appeared to be**. Its
over-abstention is substantially a reasonable response to inferentially incomplete
evidence (§S.3), and cannot be prompted away (B1, R.1). The measured headroom that
looked like a Stage 3 problem is better read as an **evidence problem** that Stage 3
merely surfaces.

Defaults are unchanged: `prompt_variant="original"`, `reasoning_mode="direct"`.
Both alternatives remain implemented, tested and available.

---

# Stage 3 close-out

**Date:** 2026-09-26. The four items left open by `docs/stage3_verdict_plan.md`.

## C.1 B2 — dead threshold rules removed

`SUPPORTS_MIN_CONFIDENCE`/`DEMOTED_CONFIDENCE`/`REFUTES_LOW_CONFIDENCE` and the
branches using them are gone. They fired on **0 of 150** decisions (§1) because the
model's confidence floor is 0.8, so both thresholds were unreachable.

**This is a clarity change and must not be reported as an improvement.** No verdict
behaviour changes for the current model. What replaces them is observability: a
confidence below `LOW_CONFIDENCE_WARN = 0.5` is now logged as a warning rather than
silently rewritten, so if a future model does emit low confidence it surfaces
instead of being masked.

Consequence for the docs: `IMPROVEMENT_PLAN` Priority 2.2 and
`ACADEMIC_DOCUMENTATION.md` §4.1.5/§6.2 describe these rules as an implemented
safeguard. They were never reachable. Those sections are now wrong twice over —
once for the prediction in §6.3, once for describing removed dead code.

`results/verdict/diagnose.py` still runs: the historical threshold values are kept
inside it as constants so the "could the rule ever have fired?" analysis remains
reproducible against the saved run.

## C.2 B3 — `used_evidence_ids` documented honestly, not fixed

The field is set to `[e.id for e in evidence[:10]]` — the snippets **shown** to the
model. The prompt contains no evidence IDs, so the model cannot cite and never
reports which snippets it relied on. Calling it "used" overstates what is known,
and `models.py` previously described it as *"IDs of evidence snippets referenced in
the verdict"*, which was simply false.

Both the field description and the assignment site now state what it actually is.

**Deliberately not converted into a real citation list.** Doing that means putting
IDs into the prompt and asking for them back, which changes verdict behaviour and
therefore needs its own paired measurement — not a quiet edit during close-out.
It is a **prerequisite for Stage 4**: grounding explanations in evidence IDs is
meaningless while the IDs are fabricated.

## C.3 B4 — calibration closed as not actionable

§4 measured ECE 0.202, a +0.202 overconfidence gap, and confidence taking only four
values `{0.8, 0.9, 0.95, 1.0}` with 132 of 136 predictions in one reliability
bucket. Confidence is effectively a constant and carries almost no information.

Closed without action, for a specific reason: **nothing downstream reads it.** With
the threshold rules removed (C.1), `confidence` now feeds only display and the
explanation prompt. Calibrating a number that no decision depends on would be
effort without effect.

It becomes worth revisiting the moment something *does* depend on it — a deferral
gate, evidence ranking, or surfacing uncertainty to a user. Recorded rather than
silently dropped.

## C.4 Verification item 4 — the fake-green smoke test

`tests/test_agents_smoke.py` **exited 0 while executing nothing**: it had no
`__main__` block, so running it asserted nothing at all. Invoking its functions
directly showed **5 of 6 failing** against a pre-LLM API — `RetrievalAgent(corpus=…)`,
sync calls to `async` methods, agents constructed without their required `llm`, and
an assertion expecting the lowercasing that was deliberately removed.

A test that passes without running is worse than no test, because the suite looks
green. Rewritten against the current APIs, now actually executing, asserting
contracts rather than long-replaced stub return values, and covering the two
regressions this project cares about: that normalization preserves case, and that
retrieval populates a relevance score.

## Test suite after close-out

| file | checks | scope |
|---|---|---|
| `test_stage2_behaviour.py` | 43 | retrieval loop, scoring, enrichment, leakage, orchestration |
| `test_stage3_verdict.py` | 30 | verdict instrumentation, threshold removal, parse failures |
| `test_agents_smoke.py` | 16 | every agent constructs, is awaited correctly, honours its contract |

All offline, no network, no API keys.

## Stage 3: complete

Plan items A1-A3, B1-B4, C and all four verification points are closed. The
substantive conclusion is unchanged: the verdict stage is not the tractable
bottleneck, over-abstention is largely a reasonable response to inferentially
incomplete evidence, and the remaining levers are retrieval-side.

> **Amended across five samples; final reading 2026-10-19, §L at n=87.** The clause
> *"the remaining levers are retrieval-side"* **holds**, and more strongly than the
> closed-corpus data suggested. Supplying live full-text evidence instead of snippets
> is worth **+0.150 accuracy** (p=0.0072) and lifts the stage above its majority
> baseline — 0.828 vs 0.747, the only condition that clears it.
>
> ~~Amended 2026-10-04 at n=35: the clause "no longer follows", because live and oracle
> evidence both tied the 0.800 baseline.~~ **Withdrawn.** That rested on a single
> scoring run of 35 claims whose enrichment test was 3:2 discordant — no power rather
> than no effect.
>
> The n=35 refinement that gold evidence is a dead end **half survives**: the oracle
> ties the majority baseline exactly (0.747), so gold answers buy nothing on accuracy —
> but live full text is not separable from them (17:10, p=0.248). The honest statement
> is that **live retrieval with full text reaches gold-evidence quality**, and that
> gold evidence is not a useful ceiling, rather than that either one fails.

---

# Stage 3 revisited — verdict quality on LIVE web evidence

**Date:** 2026-10-19 · **FINAL at the collection target** · **87 scorable claims of
100 collected** · replayed from cached queries, **0 search quota** · paired McNemar on
identical claims · **3 scoring runs per condition, majority-vote labels**

Every Stage 3 measurement before this used one of two artificial evidence sources: an
AVeriTeC-derived closed corpus, or gold answers handed over directly. Neither is what
the system actually retrieves. This scores the verdict stage on **real web evidence**,
collected live across five daily batches within a 100-queries/day free tier.

> ### Revision history — this section reversed twice before settling. Read it.
>
> | | n=13 | n=35 | n=55 | n=76 | **n=87 (final)** |
> |---|---|---|---|---|---|
> | live + full text | 0.923 | 0.800 | 0.836 | 0.816 | **0.828** |
> | majority baseline | 0.692 | 0.800 | 0.782 | 0.750 | **0.747** |
> | margin over baseline | +0.231 | 0.000 | +0.054 | +0.066 | **+0.081** |
> | enrichment, paired | "generalises" | 3:2, p=1.000 | 10:1, p=0.012 | 15:5, p=0.041 | **17:4, p=0.0072** |
> | vs closed corpus | 6:0, p=0.031 | 7:2, p=0.180 | 13:4, p=0.049 | 22:5, p=0.0015 | **23:5, p=0.00091** |
> | clean subset vs its baseline | +0.084 | −0.046 | +0.020 | +0.093 | **+0.098** |
>
> **n=13 over-claimed; n=35 over-corrected.** The n=35 version stated that enrichment
> "does not replicate on live evidence" (p=1.000) and that Stage 3 beat no baseline at
> all. Both were withdrawn at n=55 and remain withdrawn: 3:2 discordant pairs was no
> power, not no effect.
>
> **At n=55 I declined to call significance on the closed-corpus comparison**, reporting
> the direction and leaving significance open. That was the right call. The discordant
> ratio sat between 3:1 and 6:1 in all five samples while the p-value crossed 0.05
> twice before settling at 0.00091.
>
> **Every quantity in this table has moved monotonically in the same direction since
> n=35**, which is what a real effect emerging from noise looks like. Earlier figures
> are kept rather than deleted, as with the withdrawn claims in
> `../evidence_retrieval/RESULTS.md` §5.

## L.1 The final result, on identical claims

All conditions are **majority-vote labels over 3 scoring runs** (§L.5).

**Read macro-F1 as the primary metric here, not accuracy.** 65 of 87 claims are
`Refuted`, so a constant predictor scores 0.747 accuracy, and §L.8 shows **no condition
is statistically distinguishable from it on accuracy**. Accuracy cannot separate this
system from a predictor that ignores the evidence; macro-F1 can, decisively. The table
is ordered by macro-F1 for that reason.

| condition | evidence chars | **macro-F1** | accuracy | abstention |
|---|---|---|---|---|
| closed corpus | — | 0.537 | 0.621 | — |
| live web, snippets | 157 | 0.550 | 0.678 | 24.1% |
| **live web + full text** | 1,535 | 0.620 | **0.828** | **9.2%** |
| **oracle (gold answers)** | ~246 | **0.641** | 0.747 | — |
| *always-REFUTES (trivial)* | — | *0.285* | *0.747* | — |
| *stratified-random (trivial)* | — | *0.331* | *0.599* | — |

Paired McNemar, identical claims:

| comparison | base-only right | live-only right | p | |
|---|---|---|---|---|
| live+fulltext vs **closed corpus** | 5 | **23** | **0.00091** | significant |
| live+fulltext vs live snippets | 4 | **17** | **0.0072** | significant |
| live+fulltext vs oracle gold | 10 | 17 | 0.248 | n.s. |

> **Corrected 2026-12-06.** This section previously led with *"live evidence with full
> text is the only condition that beats the majority-class baseline — 0.828 vs 0.747,
> +0.081."* That was **an untested point estimate**: 5 net claims out of 87, and paired
> McNemar against always-REFUTES gives **p=0.405** (§L.8). The claim is withdrawn in that
> form. On macro-F1 — the metric this project's own stated practice prefers under class
> imbalance — every condition clears every trivial baseline, and that is the defensible
> version.

**What survives on accuracy** is the *relative* ordering, which is paired-tested: live
full text beats live snippets (17:4, p=0.0072) and the closed corpus (23:5, p=0.00091).
Those comparisons are between conditions, not against a constant, and they hold.

**What does not survive** is any claim that the stage beats a trivial predictor on
accuracy. It does not, at any evidence budget (§L.8).

**On the oracle:** gold answers score 0.747 accuracy — identical to always-REFUTES — but
**0.641 macro-F1**, the best of any condition measured, above live full text's 0.620. So
on the primary metric the oracle is not merely matched by live retrieval, it is still
slightly ahead, and the paired test cannot separate them (17:10, p=0.248). **The
defensible claim is that live full-text retrieval is comparable to gold annotated
evidence**, not that it beats it — and §L.7 adds that it needs ~6× the text to get there.

## L.2 The closed-corpus comparison, settled

| sample | discordant (live : closed) | ratio | p |
|---|---|---|---|
| n=13 | 6 : 0 | 6.0 | 0.031 |
| n=35 | 7 : 2 | 3.5 | 0.180 |
| n=55 | 13 : 4 | 3.2 | 0.049 |
| n=76 | 22 : 5 | 4.4 | 0.0015 |
| **n=87** | **23 : 5** | **4.6** | **0.00091** |

**The closed corpus understates live verdict quality.** Established across five
independent samples with a ratio stable between 3:1 and 6:1, now at p<0.001.

The *magnitude* claimed at n=13 — 0.462 vs 0.923 — remains withdrawn. At n=87 the gap
is **0.621 vs 0.828**, about half what 13 claims suggested.

**Consequence for §7.3, final form** (revised 2026-12-06 after §L.8):

§7.3's original conclusion was that the verdict stage scores *below* the majority-class
baseline on accuracy while beating it on macro-F1. Measured on the closed corpus, which
§L.2 shows is the worst of the four conditions. The full live sample resolves it, but not
in the direction the n=13 reading claimed:

* **On accuracy, §7.3 stands — and more strongly than it knew.** No condition is
  distinguishable from always-REFUTES (§L.8), live full text included (p=0.405). The
  stage does not beat the prior on accuracy on *any* evidence source.
* **On macro-F1, §7.3 also stands** — it said the stage beats the baseline there, and it
  does, against degenerate and non-degenerate trivial predictors alike (§L.8).

~~The n=13 version of this section claimed §7.3's below-baseline conclusion "does not
survive contact with real retrieval".~~ **That retraction is withdrawn.** It was based on
a 13-claim accuracy point estimate. §7.3 was right on both metrics; what the closed
corpus understated was the stage's *relative* quality (§L.2), not its standing against a
trivial predictor.

## L.3 The leakage control — the effect is the opposite of what I reported

Each subset against **its own** majority baseline:

| subset | n | baseline | snippets | full text | paired (ft:sn) | p |
|---|---|---|---|---|---|---|
| fact-check page retrieved | 36 | 0.722 | 0.722 (+0.000) | 0.778 (+0.056) | 5 : 3 | 0.73 |
| **no fact-check page** | **51** | 0.765 | 0.647 (−0.118) | **0.863 (+0.098)** | **12 : 1** | **0.0034** |

**The enrichment benefit exists only where no fact-checker was found.** Full text is
*better* on the clean subset (0.863) than on the leaky one (0.778).

The full-text leakage advantage has gone monotonically negative as the sample grew:

| n=35 | n=55 | n=76 | **n=87** |
|---|---|---|---|
| +0.196 | +0.033 | −0.049 | **−0.085** |

At n=35 I wrote that *"the apparent competence of Stage 3 on live evidence is
substantially the system finding a fact-checker who already answered the question."*
**That is contradicted, and the reversal is now large and stable.**

The mechanism appears to be the reverse of what I assumed: when a fact-checking page is
retrieved, its *snippet* already states the verdict, so fetching the full article adds
nothing (5:3, n.s. — and snippets alone exactly match that subset's baseline). When no
fact-checker is present, the system must reason from primary evidence, and full text is
what enables it (12:1, p=0.0034).

**Leakage was masking the enrichment effect, not manufacturing it.** The finding is
strongest precisely where the system is doing real work.

## L.4 Full-text enrichment — the project's largest measured improvement

| | n=35 (withdrawn) | n=55 | n=76 | **n=87 (final)** |
|---|---|---|---|---|
| evidence volume | 158 → 1,439 | 157 → 1,547 | 157 → 1,523 | 157 → 1,535 (**9.8×**) |
| accuracy | 0.771 → 0.800 | 0.673 → 0.836 | 0.684 → 0.816 | **0.678 → 0.828 (+0.150)** |
| macro-F1 | 0.636 → 0.597 | 0.515 → 0.644 | 0.552 → 0.607 | **0.550 → 0.620 (+0.070)** |
| abstention | 17.1% → 14.3% | 21.8% → 7.3% | 23.7% → 10.5% | **24.1% → 9.2%** |
| paired McNemar | 3:2, **p=1.000** | 10:1, p=0.012 | 15:5, p=0.041 | **17:4, p=0.0072** |

Enrichment is worth **+0.150 accuracy, +0.070 macro-F1**, and cuts abstention by nearly
two-thirds. Significant at n=55, 76 and 87, and significant on the leakage-free subset
alone (§L.3).

§10's closed-corpus result (+0.081, p=0.043) therefore **generalises to live web pages
and roughly doubles in size there**. The scope limit added to
`../evidence_retrieval/RESULTS.md` §10 on 2026-10-04 was wrong and has been removed.

Per class, the gain is broad: `SUPPORTS` recall 0.588 → 0.824 and `REFUTES` 0.708 →
0.877, while `NOT_ENOUGH_INFO` falls 0.6 → 0.2 — the abstention drop is the mechanism,
and with 5 such claims that class is noise.

Fetch reliability at full scale: **705 page fetches, 78 failed (11%)**, consistent with
§9 given retries and snippet fallback.
## L.5 Measurement stability — the methodological finding

The verdict call runs at **temperature 0.2 and is not cached**, so scoring the same
claims twice does not give the same answer. At n=87, 3 runs per condition:

| condition | per-run accuracy | spread | labels unstable | variance sources |
|---|---|---|---|---|
| live snippets | 0.678, 0.678, 0.678 | 0.000 | 0 / 87 | verdict call |
| live full text | 0.816, 0.828, 0.828 | 0.011 | 1 / 87 | verdict call |
| oracle gold | 0.736, 0.736, 0.747 | 0.011 | 2 / 87 | verdict call |
| **closed corpus** | 0.609, 0.621, 0.609 | 0.011 | **10 / 87** | verdict **+ retrieval** |

**A refinement to what was written at n=76: spread is a poor instability measure, and
the unstable-label count is the honest one.** At n=76 the closed corpus had spread
0.053 with 7 unstable labels; here it has spread **0.011** with **10** unstable labels —
more churn, less visible movement, because flips cancelled. Reporting only the spread
would have made this run look four times more stable than the last while the underlying
labels were *less* stable. Both figures are now recorded by the harnesses.

The closed corpus churns 5–10× more labels than the live conditions, as predicted in
`same_claim_baselines.py` before the run, because query generation at temperature 0.3
means each run retrieves a different document set. **Any single-run closed-corpus
figure should be treated as ±0.05**, which is larger than most effects this project has
measured on that corpus.

Larger samples are more reproducible as well as better powered: at n=55 the live
conditions moved 0.018–0.036 and a paired p-value crossed 0.05 on identical data
(0.012, 0.006, 0.065); at n=76 and n=87 they move 0.000–0.011.

Consequences:

* **Every Stage 3 figure recorded before 2026-10-08 is a single scoring run**, and
  closed-corpus figures among them carry ±0.05 rather than ±0.02.
* **Findings with one-sided discordant counts are robust.** §S.3's justification result
  (0/9, 0/13) would need several labels to flip *against* the effect.
* **Findings with near-balanced small counts are not measurements.** The n=35
  enrichment test (3:2) is the clearest case; the full sample put it at 17:4.
* Both `live_evidence_verdict.py` and `same_claim_baselines.py` take **`--repeat N`**,
  reporting per-run accuracy, spread, unstable-label counts and a majority-vote label.
  All of §L uses the majority vote.

**Majority voting reduces this but does not remove it — added from §L.7.** The `full`
condition has now been measured twice under the identical 3-run majority-vote protocol on
identical claims: **0.828** in §L.1 and **0.805** in §L.7. Within-triple spread was only
0.011 both times, so the ±0.02 band survives the vote.

Read every §L figure as **±0.02 even where it carries a majority vote** — three decimals
overstate the precision, and §L.1's "+0.081 over baseline" is more honestly +0.06 to
+0.08. No conclusion changes (`full` remains the only condition clearing 0.747), but the
quoted margins are tighter than the measurement supports.

§L.7 also found the **short conditions are the noisy ones**: snippet and head250 gave 3
unstable labels each (spread 0.023 and 0.035) against zero for sel600. Thin evidence
leaves the verdict underdetermined, so instability is itself a function of how much
evidence the stage is given.

This was a measurement-infrastructure defect present from the start of Stage 3 work,
unnoticed because nothing ever re-ran the same condition twice. It caused one published
conclusion to be wrong (§L.4 at n=35) and one to be stated and corrected mid-write (the
oracle at n=55, which moved 0.764 → 0.782 between drafts).

## L.6 What this does and does not establish

**Establishes:**
* **The stage beats every trivial predictor on macro-F1** — 0.620 at full text, 0.600
  at sel600, against 0.331 for the strongest non-degenerate baseline (§L.8). It does
  **not** beat a constant predictor on accuracy at any evidence budget (p=0.30–1.00),
  so macro-F1 is the metric that carries this result. ~~0.828 vs 0.747 (+0.081)~~ was an
  untested accuracy point estimate and is withdrawn as a headline.
* **Relative comparisons on accuracy do hold**, being paired and between conditions:
  full text beats snippets (17:4, p=0.0072) and the closed corpus (23:5, p=0.00091), and
  the margin is larger on the leakage-free subset (0.863 vs 0.765, +0.098).
* **Live full-text retrieval is comparable to gold annotated evidence — at ~6× the
  volume.** Not separable by paired test (17:10, p=0.248). On macro-F1 the oracle is
  still slightly ahead (0.641 vs 0.620). **Qualified by §L.7:** at the oracle's own ~246
  characters, live article prose scores 0.678 accuracy against the oracle's 0.747. Per
  character gold answers are the better evidence; live retrieval wins by supplying far
  more text, not better text.
* **Gold evidence is not a useful accuracy ceiling** — the oracle ties always-REFUTES
  at 0.747 — but it **is** the macro-F1 ceiling of everything measured (0.641). The two
  readings differ because accuracy on this label mix is near-uninformative (§L.8).
  AVeriTeC's ~246-character answers are terse, but per character they are the densest
  evidence tested (§L.7).
* **The closed corpus understates live verdict quality** (23:5, p=0.00091), established
  over five samples. Every closed-corpus conclusion in this project is a lower bound.
* **Full-text enrichment is the project's largest measured improvement**: +0.150
  accuracy, +0.070 macro-F1, abstention 24.1% → 9.2%, p=0.0072, surviving the leakage
  control. §10 generalises to the live web and roughly doubles there.
* **Fact-check leakage masks the enrichment effect rather than creating it** (§L.3) —
  the reverse of what the n=35 version of this section reported, now monotonic across
  four sample sizes.
* **The verdict stage is not deterministic**, and closed-corpus measurements churn
  5–10× more labels than live ones (§L.5). This is the most transferable finding here.

**Does not establish:**
* That live full text *exceeds* gold evidence. The 0.081 gap is not separable (p=0.248).
* ~~Whether the enrichment gain is **volume or quality**.~~ **Resolved by §L.7: volume.**
  199 characters of real article prose is statistically indistinguishable from a
  157-character snippet (7:6, p=1.000), while volume is significant (full vs sel250,
  14:3, p=0.0127). Relevance selection also adds nothing at a tight budget (6:6,
  p=1.000).
* Reliable per-class numbers. 17 `Supported` and 5 `Not Enough Evidence` claims;
  `NOT_ENOUGH_INFO` recall is noise.
* **Any claim about absolute quality.** §L.8's baselines all ignore the evidence
  entirely, so "better than chance" is the strongest standing claim. No retrieval-free
  LLM baseline — the obvious "can the model just answer from parametric knowledge?"
  control — has been measured.
* Anything about Stage 4 (explanation), still unmeasured.

**Caveats:**
* 13 of the 100 live claims are `Conflicting/Cherrypicking` and excluded from scoring.
* The majority baseline **drifted across batches** (0.692 → 0.800 → 0.782 → 0.750 →
  0.747) as the label mix changed. Each sample must be read against its own baseline;
  comparing an accuracy from one to a baseline from another produced the n=13
  over-claim.
* The live sample is **somewhat easier than the benchmark average** on the closed
  corpus (0.621 vs 0.544 on n=136), though §L.5 puts ±0.05 on both.
* The fact-check detector is domain-based and misses fact-checking content elsewhere,
  so the "no fact-check page" subset is a lower bound on leakage.
* **The search engine's configured scope is not recorded anywhere in this repository**
  (`../evidence_retrieval/RESULTS.md` §11.5). Whole-web scope is strongly indicated by
  the retrieved domain distribution — 455 distinct domains across 389 queries — but
  never verified. If the engine were site-restricted, every finding here would be
  silently scoped to those sites.
* Replayed from cached queries: the web as of 2026-09-26, 10-04, 10-07, 10-10, 10-18.

**Next:**

1. ~~**Volume vs quality.**~~ **Done — §L.7.** The answer is volume. Two follow-ups it
   opened: macro-F1 saturates at ~330 characters while accuracy does not, so the right
   `MAX_SOURCE_CHARS` depends on which metric the system is optimised for; and the
   oracle comparison in §L.7 is descriptive only, because `same_claim_baselines.py`
   saves aggregates rather than per-claim predictions.
2. **Re-check pre-2026-10-08 Stage 3 findings** with near-balanced discordant counts,
   now that `--repeat` exists. Closed-corpus-based ones first, at ±0.05.
3. **Measure a retrieval-free LLM baseline.** §L.8 shows the stage beats predictors
   that ignore the evidence, which is a floor. The question it cannot answer is whether
   retrieval beats the model answering from parametric knowledge alone — a cheap,
   zero-quota control that would turn "better than chance" into a claim about retrieval's
   contribution.
4. **Measure the sufficiency gate** that decides whether a second retrieval round runs.
   It fires on 41% of claims with an unexplained 31–55% spread across batches
   (`../evidence_retrieval/RESULTS.md` §11.5) and is the binding constraint on the
   retrieval loop.
4. **Stage 4 (explanation) remains entirely unmeasured** — the last unevaluated stage.
## L.7 Volume or quality? It is volume — and that reframes §L.1

**Date:** 2026-12-06 · n=87, same claims · 5 conditions × 3 scoring runs, 1,305 verdict
calls, **0 llm_errors, 0 parse_failures** · 0 search quota
· `volume_vs_quality.py` / `volume_vs_quality_dev.json`

§L.4 found enrichment worth +0.150 accuracy but could not say why: snippet and full text
differ in volume (157 vs 1,535 chars) *and* in kind (a Google-written summary vs
claim-relevant article prose). §L.6 named separating them as the most informative
remaining experiment. This holds retrieval, document choice and the selection mechanism
constant and varies only the character budget given to `select_passages`.

| condition | chars | enriched | accuracy | macro-F1 | abstention | SUPP / REFU / NEI recall |
|---|---|---|---|---|---|---|
| snippet | 157 | 0.00 / 3 | 0.667 | 0.543 | 25.3% | 0.588 / 0.692 / 0.60 |
| sel250 | 184 | 2.11 / 3 | 0.678 | 0.564 | 25.3% | 0.647 / 0.692 / 0.60 |
| head250 | 199 | 2.30 / 3 | 0.678 | 0.546 | 26.4% | 0.529 / 0.723 / 0.60 |
| sel600 | 332 | 2.30 / 3 | 0.736 | **0.600** | 21.8% | 0.647 / 0.769 / 0.60 |
| **full** | 1,535 | 2.30 / 3 | **0.805** | 0.598 | **11.5%** | 0.765 / 0.862 / 0.20 |
| majority baseline | — | — | 0.747 | — | — | — |
| *oracle, gold answers (§L.1)* | *~246* | — | *0.747* | *0.641* | — | — |

| paired comparison | discordant | p | |
|---|---|---|---|
| sel250 vs snippet | 7 : 6 | 1.000 | n.s. |
| sel250 vs head250 | 6 : 6 | 1.000 | n.s. |
| sel600 vs sel250 | 8 : 3 | 0.227 | n.s. |
| **full vs sel250** | **14 : 3** | **0.0127** | significant |
| **full vs snippet** | **17 : 5** | **0.0169** | significant |

### The answer is MORE TEXT

`head250` — 199 characters, every document carrying real article prose — **recovers only
+8% of the snippet→full gain at 13% of full's volume**, and is statistically
indistinguishable from the 157-character Google snippet (7:6, p=1.000). What *is*
significant is volume: full vs sel250 is 14:3, p=0.0127.

So the §L.4 effect is not article prose being better evidence than a search snippet. At
comparable length it is not better at all. **It is having more of it.**

**Relevance selection also earns nothing at a tight budget.** `sel250` (claim-relevant
paragraph scoring) and `head250` (blind head truncation) tie exactly, 6:6, p=1.000.
`select_passages` pays off only when there is budget to choose *within* — which is
consistent with §10.3's finding that enrichment saturates at ~3 documents rather than
being about which passages are picked.

The dose-response is clean and roughly linear in log characters:
**0.667 → 0.678 → 0.736 → 0.805** across 157 → 184 → 332 → 1,535 chars.

### The mechanism is abstention, and it is not merely prior-matching

Abstention falls **25.3% → 11.5%**, and the obvious worry is that on a 65/87 `REFUTES`
sample, any reduction in abstention raises accuracy mechanically. The per-class recalls
say it is more than that: `SUPPORTS` recall rises **0.588 → 0.765** and `REFUTES`
**0.692 → 0.862**, by roughly the same margin. Volume converts abstentions into correct
verdicts in *both* substantive classes, not just the majority one.

The cost lands on the abstain class: `NOT_ENOUGH_INFO` recall falls 0.60 → 0.20, i.e.
3 of 5 such claims to 1 of 5. That is why **macro-F1 saturates at ~332 characters**
(0.600 at sel600 vs 0.598 at full) while accuracy keeps climbing. Two operating points
follow, and they differ:

* **maximise accuracy** → more text; the curve had not flattened at 1,535 chars.
* **maximise balanced performance** → ~330 chars; beyond that the gain is bought by
  abstaining less than the evidence warrants.

### This partially walks back §L.6 on gold evidence

§L.6 concluded that **"live full-text retrieval is at least as good as gold annotated
evidence."** At matched volume that is false. The oracle scores **0.747 at ~246
characters**; live article prose at 184–199 characters scores **0.678**, and needs ~330
characters to reach 0.736 and the full 1,535 to pass it at 0.805.

**Per character, AVeriTeC's gold answers are better evidence than retrieved article
prose** — roughly 6× denser by this measure. The §L.6 claim survives only with its
volume stated: live retrieval matches gold-evidence quality *when given about six times
as much text*. That is still a useful result for a deployed system, which has no gold
annotations and does have the article, but it is a weaker claim than §L.6 made.

*Caveat:* this oracle comparison is **descriptive, not paired.** `same_claim_baselines.py`
stores only aggregates, not per-claim oracle predictions, so no McNemar is possible
against it. Saving per-claim predictions there would make this testable.

### A refinement to §L.5: majority-vote-of-3 is itself unstable

The `full` condition here is identical to §L.1's `live + full text` — same claims, same
budget, same majority-vote-over-3 protocol. §L.1 reports **0.828**; this run reports
**0.805**. Both are 3-run majority votes, and the within-triple spread was only 0.011.

So **majority voting over 3 runs reduces the temperature-0.2 instability but does not
remove it** — two independent triples of the same condition differ by 0.023. Figures in
§L should be read as ±0.02 even where they carry a majority vote, and §L.1's "+0.081
over baseline" is more honestly +0.06 to +0.08. The conclusion is unchanged (`full` is
still the only condition clearing 0.747), but the precision implied by three decimals is
not there.

Per-condition instability this run: sel600 0 unstable labels, sel250 and full 1 each,
snippet and head250 3 each (spread 0.023 and 0.035). The short conditions are the noisy
ones, which is consistent with thin evidence leaving the verdict underdetermined.

## L.8 Against a trivial predictor: accuracy says nothing, macro-F1 says plenty

**Date:** 2026-12-06 · n=87, same claims · no LLM calls, no search quota — recomputation
over saved predictions · `trivial_baselines.py` / `trivial_baselines_dev.json`

Every Stage 3 figure in §L was quoted against **one** baseline, the majority class, and
that comparison was never actually tested. Two gaps followed, and this closes both.

### Gap 1: the accuracy claim was never tested, and does not hold

Paired McNemar of each condition against a constant `always-REFUTES` predictor:

| condition | accuracy | system-only right | baseline-only right | p | |
|---|---|---|---|---|---|
| snippet | 0.667 | 13 | 20 | 0.296 | not distinguishable |
| sel250 | 0.678 | 14 | 20 | 0.392 | not distinguishable |
| head250 | 0.678 | 12 | 18 | 0.362 | not distinguishable |
| sel600 | 0.736 | 14 | 15 | 1.000 | not distinguishable |
| **full** | **0.805** | 14 | 9 | **0.405** | **not distinguishable** |

**No evidence configuration beats a constant predictor on accuracy.** The best case is
14 claims right that the constant misses against 9 the other way — 5 net claims out of
87, with 23 discordant pairs. §L.1's "+0.081 over baseline" was a point estimate with
nothing behind it.

### Gap 2: the macro-F1 claim had no fair comparison — now it does, and it holds

A constant predictor scores macro-F1 0.285 *structurally*: zero recall on two of three
classes. Beating that is close to tautological, so two non-degenerate trivial baselines
were added, each drawn 10,000 times:

| baseline | accuracy | macro-F1 | macro-F1 95% interval | macro-F1 best of 10,000 |
|---|---|---|---|---|
| always-REFUTES | 0.747 | 0.285 | — | — |
| always-SUPPORTS | 0.195 | 0.109 | — | — |
| always-NOT_ENOUGH_INFO | 0.057 | 0.036 | — | — |
| uniform-random (⅓ each) | 0.334 | 0.268 | [0.185, 0.356] | 0.456 |
| **stratified-random** (gold prior) | 0.599 | **0.331** | [0.250, 0.445] | **0.562** |

Against the strongest of them, stratified-random at 0.331:

| condition | macro-F1 | delta | p |
|---|---|---|---|
| snippet | 0.543 | +0.212 | 0.0004 |
| sel250 | 0.564 | +0.233 | 0.0001 |
| head250 | 0.546 | +0.215 | 0.0002 |
| **sel600** | **0.600** | **+0.269** | **0.0001** |
| full | 0.598 | +0.267 | 0.0001 |

**The macro-F1 result is not tautological.** The luckiest of 10,000 stratified-random
draws reached 0.562 — still short of the system's 0.598. Every condition, including
bare snippets, is clear of every trivial baseline.

### The honest two-line summary of Stage 3

> **accuracy** — indistinguishable from always-REFUTES at every evidence budget
> **macro-F1** — clear of every trivial baseline, by +0.267 at full text

Both are true, and the tension between them *is* the finding. The stage genuinely
classifies — `SUPPORTS` recall 0.765, `REFUTES` 0.862 at full text — but on a
75%-skewed label distribution that competence does not show up as accuracy, because
the cheapest possible predictor already gets 75% right.

**This is what `IMPROVEMENT_PLAN`'s "prefer macro-F1 under class imbalance, and report
both" was for.** §L recorded both from the start but then wrote its headline
conclusions around accuracy and the 0.747 figure, which is how an untested claim became
the section's lead for two months. §L.1 and §L.2 are corrected in place.

### What this does not rescue

Beating a trivial baseline is a floor, not a result. `sel600` and `full` sit at
macro-F1 ~0.60 with `NOT_ENOUGH_INFO` recall of 0.60 and 0.20 respectively — the stage
is weakest exactly where abstention should be most informative. And the comparison here
is against predictors that ignore the evidence entirely; **no trained or retrieval-free
LLM baseline has been measured**, so "better than chance" is the strongest standing
claim about absolute quality.

## Files

- `diagnose.py` / `diagnosis_dev.json` — Phase A harness and results
- `compare_prompts.py` — prompt/reasoning arm comparison harness
- `prompt_comparison_b1_dev.json` — Phase B1 first run (original vs symmetric)
- `prompt_comparison_dev.json` — later three-arm run (direct / symmetric / synthesis)
- `evidence_sufficiency.py` / `evidence_sufficiency_dev.json` — the S.1-S.3 experiment
- `live_evidence_verdict.py` / `live_evidence_verdict_dev.json` — §L live-evidence verdicts
- `trivial_baselines.py` / `trivial_baselines_dev.json` — §L.8, the stage against
  constant and random predictors. Accuracy via paired McNemar, macro-F1 against 10,000
  draws each of uniform- and stratified-random. No LLM calls, no search quota.
- `volume_vs_quality.py` / `volume_vs_quality_dev.json` — §L.7, the volume-vs-quality
  experiment: 5 evidence-budget conditions on identical claims and retrieval, 0 search
  quota. Aborts without writing a file if any verdict call fails at the LLM.
- `same_claim_baselines.py` / `same_claim_baselines_dev.json` — §L.1-L.2 oracle and
  closed-corpus baselines re-measured on the *same* claims, with paired McNemar.
  Re-run this after every live batch: the live sample grows, and §L shows a sample
  that looked representative at n=13 was not.
- `same_claim_baselines_dev.json` — baselines re-measured on the same 13 claims
