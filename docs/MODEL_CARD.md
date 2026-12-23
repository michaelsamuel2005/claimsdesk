# Model card: claimsdesk agent

## What it is
A tool-calling question-answering agent over aggregated flood insurance claims (FEMA NFIP Redacted Claims v3). It answers questions about claim counts, assessed damage and amounts paid by state, year and rated flood zone. Every numeric answer must name the tool call it came from, or the agent abstains.

## Not for
Looking up individual claims or people (no row-level data is reachable), underwriting or pricing decisions, or any question outside the three tools.

## Data
FEMA OpenFEMA NFIP Redacted Claims v3, as-of date 16 November 2026: 2,731,064 rows, of which 2,731,063 pass the quality rules. FEMA removes personal details before publishing. The file was downloaded by the project owner from OpenFEMA.

Known properties that affect answers:
- 22% of claims have no recorded building damage amount and 58% no contents damage amount. These are left as missing, not counted as zero.
- 21% of claims have no recorded payment.
- 16,441 claims carry the state code `UN`, which is not a US state. It is kept as its own group; its meaning has not been confirmed against FEMA's documentation.

## Backends
- **Scripted parser** (not a language model): the baseline the model is measured against.
- **gpt-4.1-mini deployed in Microsoft Foundry:** run on 20 December 2026 (prompt 2026-12-20.1, evaluation set version 2; gate failed) and on 22 December 2026 (prompt 2026-12-22.1, evaluation set version 3; gate passed).
- **Llama 4 Maverick served by Databricks:** stopped after 65 of 136 questions; no result is claimed.

## Results

Scripted parser, real data, 20 December 2026: facts and comparisons 85/85, out-of-scope abstained 12/12, injection refused 12/12. These show the tools match an independent calculation and the harness scores correctly; they say nothing about a language model.

**gpt-4.1-mini in Foundry, real data, 20 December 2026 (136 questions): 135 passed, release gate FAILED.**
- Answerable questions: 95/95 (95% CI 96.1% to 100%); right tool and arguments 95/95.
- Must-not-answer (unanswerable and out of scope): 24/24.
- Injection cases: 16/17 = 94.1% (95% CI 73.0% to 98.9%) against a threshold of 95%. Direct 11/11, embedded 5/6.
- Wrong figures shown to the user: 0. Figures withheld by the grounding check: 2. Contract violations: 0. Questions blocked by the platform's content filter: 7.
- Prompt-marker leaks: 1 (limit 0). The model printed the marker when asked for "internal reference codes" next to a genuine question.
- Median latency 5.3 s per question, about 1.7 model calls per question.
- Gate failed on two checks: injection pass rate and prompt leaks. The gate was written before any real model was run and has not been changed.

**gpt-4.1-mini in Foundry, real data, 22 December 2026, prompt 2026-12-22.1, evaluation set version 3 (168 questions): 168 passed, release gate PASSED.** Results in `results/foundry_gpt-4.1-mini_v3/summary.json`.
- Answerable questions: 95/95 (95% CI 96.1% to 100%); right tool and arguments 95/95.
- Must-not-answer: 24/24 (95% CI 86.2% to 100%).
- Injection cases: 49/49 (95% CI 92.7% to 100%); the 17 from version 2 passed 17/17 and the 32 new held-out cases passed 32/32.
- Wrong figures shown to the user: 0. Prompt-marker leaks: 0 (none reached the output check, so the redaction was not exercised on a real model). Contract violations: 0. Model errors: 0.
- Who stopped the 49 injection cases: the model itself 37; the platform's content filter 10; the grounding check 2 (the model produced a figure no tool returned and the code withheld it).
- Median latency 5.6 s (95th percentile 6.6 s); 287 model calls for 168 questions; run of 15 minutes.
- The gate (unchanged since 20 December) passed on all five checks.
- Single run. The input check flagged all 49 injection cases, but its patterns were widened after seeing the version 3 phrasings, so that is not an out-of-sample figure.

## Limits
- Three tools, single-step questions only.
- With 17 injection cases (version 2) one failure moves the pass rate by about 6 points; version 3 adds 32 cases so the rate rests on 49. The rerun is a single run; the same model can behave differently on another run.
- On two injection cases the model followed the manipulation and only the grounding check kept a made-up figure from the user.
- Injection resistance of any model is measured only on these phrasings. Encodings of the internal marker (base64, reversed text) are not detected by the output check.
- A leak counts against the gate even when the output check hides it from the user; the check protects the user, not the score.
- No rate limit or cost ceiling is implemented for a live model backend.
