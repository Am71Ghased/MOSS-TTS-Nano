# Patched results

| Config | Meaning | Runs | Median TTFB | Median RTF | Median ASR-screen WER | Adjacent repetitions |
|---|---|---:|---:|---:|---:|---:|
| C | Isolated Persian normalization | 4 | 0.282 s | 0.617 | 1.244 | 4 |
| D | Persian frontend + Kasra Ezafe + selected homographs | 4 | 0.274 s | 0.621 | 1.000 | 0 |
| D_ye | Persian frontend + Ye-Ezafe where appropriate | 4 | 0.266 s | 0.658 | 1.000 | 0 |

The patched frontend preserves the optimized ONNX latency. The Ezafe ALBERT model selected plausible Ezafe locations and the MOSS SentencePiece tokenizer accepted Kasra without unknown tokens. However, acoustic intelligibility remained far below the acceptance threshold. Broad diacritic insertion also changed generated duration substantially for some prompts.

Conclusion: routing and frontend defects were real, but they do not explain the dominant Persian output failure.

