# Persian ONNX benchmark report

Generated: 2026-08-11T09:37:39.082582+00:00

## Reference audio

```json
{
  "path": "<reference-wav>",
  "duration_seconds": 8.0,
  "sample_rate": 48000,
  "channels": 2,
  "peak_dbfs": -5.99994884152935,
  "rms_dbfs": -24.762227269185235,
  "clipping_ratio": 0.0,
  "dc_offset": -9.700059890747071e-06,
  "silence_ratio": 0.0025,
  "noise_floor_dbfs": -41.956114177081744,
  "snr_proxy_db": 17.19388690789651,
  "suitable": true,
  "warnings": []
}
```

## Latency by configuration/profile

| Config | Sampling | Runs | Median warm TTFB (s) | Median RTF | P95 RTF | Skipped/repeated word metric |
|---|---:|---:|---:|---:|---:|---|
| D | anti_repeat | 4 | 0.348 | 1.364 | 1.513 | NOT MEASURED (supply --asr-hypotheses-jsonl or manual review) |
| D | balanced | 4 | 0.340 | 1.472 | 1.573 | NOT MEASURED (supply --asr-hypotheses-jsonl or manual review) |
| D | conservative | 4 | 0.329 | 1.589 | 1.645 | NOT MEASURED (supply --asr-hypotheses-jsonl or manual review) |
| D | greedy | 4 | 0.306 | 1.352 | 1.412 | NOT MEASURED (supply --asr-hypotheses-jsonl or manual review) |
| D | low_temp | 4 | 0.324 | 1.448 | 1.476 | NOT MEASURED (supply --asr-hypotheses-jsonl or manual review) |
| D | upstream | 4 | 0.301 | 0.630 | 0.729 | NOT MEASURED (supply --asr-hypotheses-jsonl or manual review) |

## Acceptance gate (machine-measured subset)

- TTFB > 1.0 s: 0/24 runs.
- RTF >= 1.0: 20/24 runs.
- ASR-screened WER: NOT MEASURED.
- Adjacent repeated words found by ASR screening: 0.
- Word deletion/repetition, Ezafe correctness, homograph correctness, robotic cadence, and natural phrase boundaries require ASR/manual listening; they are not inferred from latency.

## Explicit recommendation

**NO KEEP/DROP DECISION: manual quality gates are incomplete**

The DROP decision is allowed on a hard failure: intelligibility/word preservation failed even though latency passed. A KEEP decision would require all manual gates to pass as well.
