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
