# Persian ONNX benchmark report

Generated: 2026-08-11T09:37:38.944489+00:00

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
| A | upstream | 4 | 0.302 | 0.700 | 0.775 | WER median=0.944 |
| B | upstream | 4 | 0.277 | 0.681 | 0.715 | WER median=1.194 |
| C | upstream | 4 | 0.282 | 0.617 | 0.770 | WER median=1.244 |
| D | upstream | 4 | 0.274 | 0.621 | 0.753 | WER median=1.000 |
| D_ye | upstream | 4 | 0.266 | 0.658 | 0.741 | WER median=1.000 |

## Acceptance gate (machine-measured subset)

- TTFB > 1.0 s: 0/20 runs.
- RTF >= 1.0: 0/20 runs.
- ASR-screened median WER: 1.000.
- Adjacent repeated words found by ASR screening: 11.
- Word deletion/repetition, Ezafe correctness, homograph correctness, robotic cadence, and natural phrase boundaries require ASR/manual listening; they are not inferred from latency.

## Explicit recommendation

**DROP MOSS FOR PERSIAN**

The DROP decision is allowed on a hard failure: intelligibility/word preservation failed even though latency passed. A KEEP decision would require all manual gates to pass as well.
