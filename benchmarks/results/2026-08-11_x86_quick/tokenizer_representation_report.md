# Persian tokenizer representation report

The upstream SentencePiece tokenizer was probed before changing model weights.

| Input | Token behavior |
|---|---|
| `کتاب خوب من` | Persian characters are mostly individual/subword tokens; no unknown tokens. |
| `کتابِ خوبِ من` | Kasra U+0650 has a dedicated token (`ِ`); no unknown tokens. |
| `خانهٔ بزرگ` | Hamza-above U+0654 falls back to byte tokens. |
| `خانه‌ی بزرگ` | Persian letters tokenize normally, but ZWNJ is normalized as a word boundary. |
| `می‌خواهم` | Tokenizer decode returns `می خواهم`; ZWNJ is lost. |
| Latin GE2PE output | Tokenizable because the model is multilingual, but tokenizability is not evidence that Persian phoneme strings are an accepted acoustic control representation. |

Kasra is therefore the safest experimental Ezafe representation for this checkpoint. Ye-Ezafe remains useful as an A/B candidate for words ending in `ه`, but its Hamza code point has weaker tokenizer coverage. Fully replacing Persian script with GE2PE phonemes is not enabled by default.

