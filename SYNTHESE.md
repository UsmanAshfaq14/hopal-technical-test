# Synthesis: LLM process models for an emergency department

## Résumé

(in French, to be written)

## Task 1: cleaning the log

The raw file has 13,845 rows and 2,040 distinct stay IDs. Every anomaly is detected by an explicit
rule in `src/cleaning.py`, and its treatment is counted (`outputs/anomaly_report.csv`):

| Anomaly | Rows | Cases | Treatment | Reason |
|---|---|---|---|---|
| Trailing space in the stay ID | 40 | 40 | correct | the same stay written two ways (2,040 IDs become 2,000) |
| Activity label variants (case, spelling, synonyms) | 471 | 411 | correct | 24 raw labels for 12 activities; two spellings never appear in the same stay |
| Test events (`TEST_SYSTEME`, `ADMIN_SIH`) | 13 | 12 | delete | system tests, not patients |
| Day-first timestamps (`%d/%m/%Y %H:%M`) | 414 | 369 | correct | second format, unambiguous, parsed explicitly |
| Exact duplicate rows | 262 | 250 | delete | the same event recorded twice |
| Near-duplicates (same stay, activity and time) | 8 | | delete | the most complete row is kept |
| Missing timestamp | 206 | 198 | delete the case | the order of the events cannot be known |
| RADIO_2 clock about 60 min late (20 to 22 January) | 35 | 35 | correct | shifted back by 60 min |
| Missing resource, single possible resource | 106 | 104 | correct | the activity is always done by the same resource |
| Missing resource, several possible | 171 | 163 | keep | filled with `INCONNU`, not used for control flow |
| Missing ccmu | 135 | 129 | correct | constant within a stay, copied from the stay |

After cleaning: 12,157 events in 1,802 stays. Every stay starts with registration and ends with
exactly one end activity, and there are no duplicates, ties or impossible orders left.

Stays with a missing timestamp are dropped whole: keeping them without the event would create 28
stays starting at triage and 29 without an end, and imputing a time would invent an order.

RADIO_2 evidence: on 20 to 22 January, imaging done on RADIO_2 appears after the re-evaluation that
uses it, or even after discharge (20 stays). The median delay from consultation to imaging on RADIO_2
is 60.35 min longer inside that window than outside, while RADIO_1 stays flat (−6.58 min). Shifting
RADIO_2 back by 60 min removes all 20 violations. Doing the same on other days with a high median
creates exams before the consultation, so those days are only noise. The exact start and end hours
of the fault cannot be identified.

Descriptive statistics: 12 activities, 31 variants (37 before the RADIO_2 fix), 4 to 9 events per
stay (median 7). The 5 most frequent variants cover 53.7 % of stays and 11 variants cover 80 %.
Length of stay: median 3.29 h (IQR 2.26 to 4.54 h, max 16.11 h), rising with severity from 2.88 h
(ccmu 1) to 5.03 h (ccmu 5). Outcomes: home 1,093, hospitalisation 533, left without being seen
118, transfer 58.

Limitation: about 1.5 % of events have no timestamp, at a similar rate for every activity, so
dropping whole stays removes long stays slightly more often. Dropped and kept stays have the same
severity (p = 0.36); the outcome test gives p = 0.040, which is not significant after a Bonferroni
correction for two tests, and hospitalisation goes from 30.3 % of all stays to 29.6 % of kept stays.

## Task 2: reference model

The Inductive Miner (no noise filtering) finds this structure: registration, triage and waiting box
in sequence; then either the patient leaves without being seen, or a consultation follows. After the
consultation the doctor either decides directly, or orders Biologie and/or Imagerie (each optional,
in any order), an optional specialist opinion and a re-evaluation. The stay ends with home,
hospitalisation or transfer. There is no loop.

| Model | Fitness | Fitting traces | Precision | F1 | Petri net transitions (silent) |
|---|---|---|---|---|---|
| Inductive Miner (reference) | 1.0000 | 100 % | 0.9431 | 0.9707 | 19 (7) |
| Inductive Miner, noise 0.2 | 1.0000 | 100 % | 0.9431 | 0.9707 | 18 (6) |
| POWL miner | 0.9999 | 100 % | 0.9431 | 0.9707 | 24 (12) |

All three describe the same behaviour. Precision is below 1 mainly because the parallel
Biologie/Imagerie block allows orders that are rare in the log. The POWL miner shows 0.9999 although
every trace fits because pm4py's alignments count 1 per silent step (and 10,000 per real deviation),
so fitness differences below 0.001 are ties.

## Task 3: method

Models. Gemini 3.6 Flash (Google, size not published) against OpenAI's open-weight gpt-oss-120b
(117B parameters, 5.1B active) and gpt-oss-20b (21B, 3.6B active), which gives a family contrast,
as in the article (GPT-4 against Gemini), and a size contrast within one family. Qwen3.8-27B
(Alibaba, open weights) adds a third family. Size claims are only made where sizes are published.
Gemini runs on the Gemini API free tier, the other three on Groq's free tier.

Prompt (`outputs/llm_prompt.txt`, identical for every model). It follows the article's strategies:
a role (process modelling expert and owner of this process), knowledge injection (the model format
and its semantics), one example on an unrelated process (order handling), and a list of errors to
avoid. The main difference with the article is the input: the LLM gets a summary of the cleaned
log (the 12 activity names, all 31 variants with frequencies and the directly-follows relations,
from pm4py's own abstractions) instead of a text description, since the question is fidelity to
the log.

Output format. The LLM answers with a POWL model written in JSON (activity, silent step, choice,
loop, partial order). The article asks for Python code that builds the model and executes it; here
the JSON is parsed and validated, so no generated code is ever run, and every error can be
classified (parse, schema, unknown activity, order).

Error loop. If the answer is invalid, the errors are sent back and the LLM tries again, up to 5
times, the article's limit for critical errors. A valid model is converted to a Petri net and scored
with the same function as the reference model.

Metrics. Fitness and precision come from alignments, which find the best explanation of each trace
on the model. Token-based replay is computed as a cross-check only: it is a heuristic, and for models
that use the same activity twice it is not even deterministic (up to 0.0145 between replays of the
same gpt-oss answers), while the alignment scores are identical on every run and machine. Three
anchors, scored with the same code, help to read the numbers: the reference model (F1 0.9707), the
most frequent variant as a strict sequence (F1 0.9169) and a flower model that allows anything
(F1 0.3213).

## Evaluation protocol

Written after a one-run pilot per model and before the full benchmark results were analysed.
The prompt was not changed after the pilot, so the pilot run counts as run 1 of each model.

Gemini model: gemini-3.6-flash, the newest Flash model that answered reliably on the free tier
(3.8 and 3.7 failed 2 of 4 test calls each). After a misunderstanding, the benchmark was briefly
run with gemini-3.5-flash; it was switched back before any result was analysed. Those 8 runs are
not part of the benchmark and are kept in outputs/excluded_runs/gemini-3-5-flash/. Gemini 3.6
pilot runs 2 and 3 were deleted by mistake during that switch; run 1 was restored from git.

Question: which LLM builds the process model most faithful to the cleaned log?

Models: Gemini 3.6 Flash (Google), gpt-oss-120b and gpt-oss-20b (OpenAI open weights, two sizes
of one family), Qwen3.8-27B (Alibaba, open weights).

Identical setup for every model: same prompt (sha256 cdd8c6868b96…), temperature 1.0,
max_tokens 16000, provider default reasoning, at most 5 fix iterations, 10 independent runs.

Measured per run:
- fitness (alignments, pm4py log_fitness) and the share of traces that fit perfectly
- precision (alignments) and F1, the harmonic mean of fitness and precision
- reliability: valid model within 5 fix iterations or not, number of fix iterations, errors by category
- completeness: activities missing from the model
- size and cost: Petri net size, latency, tokens

Reference points, scored with the same code: the Inductive Miner model (F1 0.9707),
the most frequent variant as a strict sequence (F1 0.9169) and a flower model (F1 0.3213).

Analysis:
- Main criterion: F1 of the successful runs. Kruskal-Wallis across the models, then pairwise
  Mann-Whitney U tests with Holm correction (6 pairs), Cliff's delta as effect size.
- Failed runs are reported as a success rate, and in a sensitivity analysis where they count as F1 = 0.
- Alignment fitness gives partial credit, so F1 is lenient towards models that only fit some traces:
  the single most frequent path already reaches 0.917. The share of perfectly fitting traces is
  reported next to F1 and is the first tie-breaker.
- Fitness differences below 0.001 are ties: pm4py's alignments charge 1 per silent step and
  10,000 per real deviation.
- Decision rule: the most faithful LLM has the highest median F1, provided its difference with
  the others is significant after Holm correction. Otherwise the models are reported as tied and
  compared on fitting traces, then on success rate.

Amendment, made before the results were analysed: on Groq's free tier, some gpt-oss-20b requests
were rejected as too large for the 8,000 tokens-per-minute limit, apparently because the provider
counted input plus max_tokens against it. Identical requests were accepted at other times.
Almost all rejections happened on the first request, before the model produced any output, so they
say nothing about the model: these runs are excluded (kept in outputs/excluded_runs/gpt-oss-20b/)
and were retried later with the same settings. One run (run 9) was different: its first two answers
were invalid, and the request for the second fix was rejected. Since that rejection depends on the
model's invalid answers, the run counts as failed rather than excluded (rule: a provider rejection
after at least one model answer is a failure). With more fix iterations it might have succeeded,
so this choice is conservative. Lowering max_tokens for this model only would have truncated its
answers (it uses about 11,000 output tokens) and broken the identical setup. The first rejection
crashed the benchmark before the failure was recorded, and that run was re-run. In total 12 requests
were rejected; gpt-oss-20b ends with 8 scored runs, 7 of them successful. Run numbers are only file
labels: gpt-oss-20b has no run 5 and continues up to run 9 because rejected runs were moved out.

## Results

(to be written)

## Answer

(to be written)

## Limitations

(to be written)

## Relation to the article

(to be written)
