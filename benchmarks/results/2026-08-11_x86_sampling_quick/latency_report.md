# Persian latency report

These measurements are warm runs on the platform recorded in `environment.json`; they are not Mac measurements.

| Config | Profile | Median TTFB (s) | Median RTF | Max RTF |
|---|---:|---:|---:|---:|
| D | anti_repeat | 0.348 | 1.364 | 1.513 |
| D | balanced | 0.340 | 1.472 | 1.573 |
| D | conservative | 0.329 | 1.589 | 1.645 |
| D | greedy | 0.306 | 1.352 | 1.412 |
| D | low_temp | 0.324 | 1.448 | 1.476 |
| D | upstream | 0.301 | 0.630 | 0.729 |

`fixed` uses the optimized/baked ONNX sampling graph. `greedy` and `full` use slower paths and must be benchmarked separately.
