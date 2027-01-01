# Data and code access

This repository is the public code and query release for the NutriAgent
manuscript (v1.0.5). It is not a full data release. This file maps the
reproducibility items described in the manuscript to their access status.

## Public in this repository

| Item | Location |
|---|---|
| Source code | `src/` |
| System, specialist, router, and synthesis prompts | embedded in `src/agent/` |
| 54-query curated set | `queries/layer/evaluation_queries_curated.json` and `curated_queries.txt` |
| Curated-set reference answers | `queries/layer/evaluation_queries_curated.json` (`expected_behavior` for all 54 queries; `expected_outputs` for 43 queries, including all 36 numeric queries) |
| 195-query candidate pool | `queries/layer/evaluation_queries_pool195.json` and `pool195_queries.txt` |
| Architecture, synthesis, and ablation configurations | `config/` |
| Evaluation code | `src/evaluation/` |
| Model IDs | `config/models.yaml` |

Model access and price date: **2026-10-20**. The reported model IDs are:

| Role | Provider | Model ID |
|---|---|---|
| NutriAgent backbone; DeepSeek-V4-Flash baseline | SiliconFlow | `deepseek-ai/DeepSeek-V4-Flash` |
| DeepSeek-V4-Pro baseline; robustness evaluator | DeepSeek | `deepseek-v4-pro` |
| Qwen3-8B baseline | SiliconFlow | `Qwen/Qwen3-8B` |
| Qwen3.8-Flash baseline | Qwen AI Platform | `qwen3.8-flash` |
| GLM-4.5-Air baseline | SiliconFlow | `zai-org/GLM-4.5-Air` |
| MiniMax-M2.5 baseline | Tencent TokenHub | `minimax-m2.5` |
| Qwen3.8-27B backbone ablation | Qwen AI Platform | `qwen3.8-27b` |
| MiMo-V2.5-Pro primary evaluator | Xiaomi | `mimo-v2.5-pro` |
| Local embedding | local | `Qwen3-Embedding-0.6B` |
| Local NLI evaluator | local | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` |

Reported generation settings are temperature 0.0 and thinking disabled;
NutriAgent generation used a 200-token output limit and the standalone
baselines used 512 tokens. Evaluator calls used 8192 tokens. The local NLI
checkpoint is pinned to base revision `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`.
Per-model list prices are in Supplementary Table S6a. The curated query
JSON includes a reference answer (`expected_behavior`) for all 54 queries and
structured required-output slots (`expected_outputs`) for 43 queries,
including all 36 numeric queries; legacy `expected_value` fields are retained. The 195-query
candidate-pool JSON retains numeric expected values for 3 of 195 queries. The
plain-text files contain the question text and query ID only.

## Controlled access

The following materials are available on reasonable request, subject to
confidentiality, privacy, and source-licensing conditions:

- de-identified per-query expert scores;
- audit codebooks and de-identified audit records;
- the frozen model lock and run manifest, including model-file SHA256 hashes;
  public model IDs and generation settings are in `config/models.yaml` and
  `config/settings.yaml`;
- row-level provenance records underlying Supplementary Table S2, where the
  original source terms permit sharing;
- page-level manual excerpts for the 27 Chinese domestic-breed records, where
  the original source terms permit sharing;
- the 24-query external diagnostic set, available on reasonable request and
  subject to its external authors' permission.

## Not redistributed

- The layer-hen corpus, because some source terms do not clearly permit
  redistribution. Dataset-level provenance and unresolved fields are reported
  in Supplementary Table S2 (per-breed mapping in Table S2b).
- Raw expert workbooks and expert identifiers, which contain identifying
  information.
- Name/label maps, coding keys, API keys, logs, and internal audit reports.
- The internal regression test suite, which depends on the non-redistributed
  corpus.
