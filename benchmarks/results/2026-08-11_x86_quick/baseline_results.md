# Baseline results

Platform and reference details are recorded in `environment.json`. These are warm Linux x86 CPU measurements with seed 1234 and the upstream fixed ONNX sampling graph.

| Config | Meaning | Runs | Median TTFB | Median RTF | Median ASR-screen WER | Adjacent repetitions |
|---|---|---:|---:|---:|---:|---:|
| A | Frozen pre-patch routing/WeText behavior | 4 | 0.302 s | 0.700 | 0.944 | 2 |
| B | WeText disabled, upstream robust normalizer | 4 | 0.277 s | 0.681 | 1.194 | 5 |

Latency passed. Word preservation failed. Configuration A routes Persian-only text to `zh`; mixed Persian/Latin text can route to `en`. For example, upstream turned `CPU روی 85٪ است.` into a mixed English/Persian normalization and transformed semantic version digits through Chinese normalization in `نسخه 2.3.1 آماده است.`

The ASR screen is deliberately not used to score Ezafe, short vowels, cadence, or voice identity.

