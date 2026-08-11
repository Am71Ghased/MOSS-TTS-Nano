# Persian latency report

These measurements are warm runs on the platform recorded in `environment.json`; they are not Mac measurements.

| Config | Profile | Median TTFB (s) | Median RTF | Max RTF |
|---|---:|---:|---:|---:|
| A | upstream | 0.302 | 0.700 | 0.775 |
| B | upstream | 0.277 | 0.681 | 0.715 |
| C | upstream | 0.282 | 0.617 | 0.770 |
| D | upstream | 0.274 | 0.621 | 0.753 |
| D_ye | upstream | 0.266 | 0.658 | 0.741 |

`fixed` uses the optimized/baked ONNX sampling graph. `greedy` and `full` use slower paths and must be benchmarked separately.
