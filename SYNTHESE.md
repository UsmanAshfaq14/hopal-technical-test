# Synthesis: LLM process models for an emergency department

## Résumé

Ce dépôt répond aux trois tâches du test technique HOPAL. Le code, les données nettoyées et les réponses des LLM permettent de tout reproduire (voir README.md).

**Tâche 1 – Nettoyage.** Le journal brut (13 845 lignes, 2 040 identifiants) présentait des identifiants avec espace final, des variantes d'écriture des activités, des événements de test, deux formats d'horodatage, des doublons, des horodatages manquants, un décalage d'horloge de la ressource RADIO_2 (+60 min du 20 au 22 janvier), ainsi que des ressources et des niveaux CCMU manquants. Chaque anomalie est comptée et traitée (correction, suppression ou conservation), avec sa justification. Le journal nettoyé compte 12 157 événements, 1 802 passages, 12 activités et 31 variantes ; la durée médiane de séjour est de 3,3 h.

**Tâche 2 – Modèle de référence.** L'Inductive Miner rejoue toutes les traces (fitness 1,00) avec une précision de 0,943 (F1 = 0,971, calculés par alignements).

**Tâche 3 – Comparaison de LLM.** Quatre LLM reçoivent le même résumé du journal et répondent par un modèle POWL au format JSON, validé puis évalué sur le journal : Gemini 3.6 Flash (Google), gpt-oss-120b et gpt-oss-20b (OpenAI, même famille, deux tailles) et Qwen3.8-27B (Alibaba), avec 10 exécutions par modèle (8 pour gpt-oss-20b, à cause des limites du fournisseur). **Gemini 3.6 Flash construit le modèle le plus fidèle au journal** : ses 10 modèles obtiennent exactement les scores du modèle de référence (F1 = 0,971), et chacune de ses exécutions dépasse toutes celles des autres LLM (test de Mann-Whitney, p corrigé ≤ 0,001). Les trois autres ne se distinguent pas significativement sur le F1 ; leurs erreurs sont surtout sémantiques (étapes optionnelles rendues obligatoires, consultation oubliée). Aucun LLM ne fait mieux que l'Inductive Miner.

L'application Streamlit (`app.py`) affiche le modèle de référence, interroge un LLM en direct et compare les résultats.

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
dropping whole stays removes long stays slightly more often. Dropped and kept stays show no detectable
difference in severity (p = 0.36); the outcome test gives p = 0.040, which is not significant after a Bonferroni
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

All three describe the same behaviour. Precision is below 1 because, after a consultation,
the model also allows a re-evaluation without any exam or specialist opinion, which never happens
in the log. The POWL miner shows 0.9999 although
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
loop, partial order). In the article, the LLM writes Python code that calls a small set of
predefined functions; the framework checks this code and executes it to build the POWL model. Here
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

All numbers come from outputs/llm_runs.csv, outputs/llm_summary.csv and outputs/stats_tests.csv. The Comparison tab of the app shows every run.

| Model | Scored runs | Valid model | Valid first answer | F1 median | F1 mean ± sd | Fitness | Traces fitting | Precision |
|---|---|---|---|---|---|---|---|---|
| Gemini 3.6 Flash | 10 | 10 | 10 | 0.9707 | 0.9707 ± 0.0000 | 0.9999 | 100 % | 0.9431 |
| gpt-oss-120b | 10 | 10 | 10 | 0.9528 | 0.9084 ± 0.1255 | 0.9829 | 81.4 % | 0.8577 |
| gpt-oss-20b | 8 | 7 | 6 | 0.9314 | 0.8668 ± 0.1020 | 0.8541 | 23.8 % | 0.8843 |
| Qwen3.8-27B | 10 | 10 | 6 | 0.9120 | 0.9041 ± 0.0435 | 0.8910 | 21.6 % | 0.9244 |
| Inductive Miner (reference) | | | | 0.9707 | | 1.0000 | 100 % | 0.9431 |
| Most frequent variant only | | | | 0.9169 | | 0.8466 | 17.9 % | 1.0000 |
| Flower model | | | | 0.3213 | | 0.9998 | 100 % | 0.1914 |

Fitness, traces fitting and precision are means over the successful runs.

Statistical tests (F1 of the successful runs): Kruskal-Wallis rejects equal distributions (H = 24.0, p < 0.0001). In the pairwise Mann-Whitney tests with Holm correction over 6 pairs, Gemini 3.6 Flash is above each of the three other models (p_holm ≤ 0.0007, Cliff's delta = 1.0: every Gemini run is above every run of the other model). No other pair differs after correction (gpt-oss-120b vs Qwen3.8-27B: p = 0.045, p_holm = 0.135). The same holds when failed runs count as F1 = 0. On the share of fitting traces, Gemini is again above all three (p_holm ≤ 0.0036), gpt-oss-120b is above Qwen3.8-27B (p_holm = 0.0056, delta = 0.83), and gpt-oss-120b vs gpt-oss-20b is borderline (p_holm = 0.054, delta = 0.66).

No model invented or misspelled an activity, and every answer was valid JSON. All validation errors were structural (schema or order). What the models got right and wrong:

- Gemini 3.6 Flash: all 10 runs score exactly like the Inductive Miner model, and the runs inspected (1 and 8) describe the same process. Registration, triage and waiting come in sequence. The patient then either leaves without being seen, or has a consultation. After the consultation comes either one of the three outcomes directly, or optional exams (biology and imaging in any order, then an optional specialist opinion), re-evaluation and an outcome. Gemini also reproduces the reference's main imprecision: a consultation can be followed by re-evaluation without any exam, which never happens in the log.
- gpt-oss-120b: always valid at the first answer, but less stable. Most runs are close to the reference. Typical deviations are a specialist opinion running concurrently with the exams, or exams modelled as a free loop (run 6, precision 0.83). Run 4 left out Consultation médicale altogether, so only the 118 "left without being seen" stays fit (6.6 %) and F1 drops to 0.56.
- gpt-oss-20b: three of its seven valid models (runs 2, 3 and 7) write alternatives, such as leaving without being seen and the three outcomes, as separate nodes of a partial order. Every node of a partial order is executed, so these models require a patient to both leave without being seen and be consulted, and they fit 0 % of the traces. This misreads the semantics given in the prompt, and the validator cannot detect it.
- Qwen3.8-27B: it needed the fix loop in 4 of 10 runs (an invented node type, wrong order references) and always repaired its answer within 3 iterations. Its models are strict: in most runs, biology and imaging (and sometimes the specialist opinion) are required together whenever exams take place, while in the log each exam is optional on its own. This gives a high precision (0.92) but few fitting traces (22 %). Its median F1 (0.912) is below that of the single most frequent path (0.917).

## Answer

Gemini 3.6 Flash builds the process model most faithful to the log. By the decision rule fixed before the analysis, it has the highest median F1, and it differs significantly from every other model after Holm correction. It was also the most reliable model (10 valid first answers out of 10) and the most stable (identical scores in all 10 runs). Its models are as faithful as the Inductive Miner's but not more: on this log, no LLM produced a model better than the classical algorithm.

The other three models cannot be separated on F1 with 7 to 10 runs each. On the share of fitting traces, gpt-oss-120b does better than Qwen3.8-27B. Within the gpt-oss family, the larger model was more reliable (all first answers valid, against 6 of 8; no failure, against one) and fitted more traces (81 % against 24 %, borderline after correction), but its F1 is not significantly higher.

Gemini is also the slowest, at 34 s per run on average against 4 to 11 s for the models served by Groq. Latency mostly reflects the provider's hardware, not the model.

## Limitations

- One synthetic log of a simple, almost sequential process with 31 variants. Real hospital logs are noisier and far more variable. One prompt and one temperature (1.0) were tested.
- The LLMs see a complete summary of the log they are scored on (all 31 variants and the directly-follows graph), just as the Inductive Miner sees the whole log. The task is therefore generalising known behaviour, not discovering it. Results may differ when the summary has to be shortened for a larger log.
- The models are hosted free-tier endpoints. Their exact IDs and run dates are recorded, but the providers can change them. The free-tier limits cost gpt-oss-20b two runs (8 scored instead of 10) and slowed Qwen3.8-27B down.
- Gemini's size is not published, so comparisons with the open models mix family and size. The size effect is only measured inside the gpt-oss family.
- With 7 to 10 runs per model, only large differences can be detected. The differences among the three weaker models remain unresolved.
- F1 based on alignment fitness gives partial credit to traces that do not fit. The share of fitting traces and the three reference models are reported to keep this visible.
- The metrics measure faithfulness to the log. They do not measure the clinical correctness or the readability of a model.
- Cleaning choices shape the reference: 198 stays (9.9 %) were removed for missing timestamps, and the exact limits of the RADIO_2 clock fault cannot be identified (see Task 1).
- Deviations from the plan are reported in the protocol section: the excluded Gemini 3.5 runs, the lost Gemini 3.6 pilot runs 2 and 3, and the provider rejections.

## Relation to the article

This work reuses the main ideas of Kourani et al. (2024): POWL as the intermediate representation, which guarantees sound models; the four prompting strategies (role, knowledge injection, a few-shot example, negative prompting); and an error loop that sends validation errors back to the LLM, with the article's limit of 5 iterations for critical errors.

It differs in three ways. The input is a summary of an event log instead of a textual process description, so the result can be measured against the data. The LLM answers with JSON that is parsed and validated, instead of Python code that is executed, so no generated code ever runs. The evaluation is quantitative (alignment-based fitness and precision on the log, 10 runs per model and statistical tests), whereas the article inspected the generated models over 3 runs.

Two observations echo the article. The error loop works: Qwen3.8-27B needed it in 4 of 10 runs and always recovered. And a sound model is not necessarily a faithful one: every model was sound by construction, yet the main failures were semantic (alternatives written as mandatory steps, a forgotten consultation), and only conformance checking against the log revealed them. In the article, GPT-4 clearly outperformed Gemini. Here a Gemini model is the strongest, but with two years and several model generations between the studies, this says nothing general about the two vendors.
