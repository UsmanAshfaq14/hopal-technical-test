## Evaluation protocol

Written after a one-run pilot per model and before the full benchmark results were analysed.
The prompt was not changed after the pilot, so the pilot run counts as run 1 of the gpt-oss and
Qwen models. Gemini was switched from 3.6 Flash to 3.5 Flash after the pilot, so all 10 of its
runs come from the benchmark itself.

Question: which LLM builds the process model most faithful to the cleaned log?

Models: Gemini 3.5 Flash (Google), gpt-oss-120b and gpt-oss-20b (OpenAI open weights, two sizes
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
