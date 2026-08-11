# Persian quality/error report

Faster-Whisper small was used only to screen word preservation. It cannot score Ezafe, short vowels, homograph pronunciation, cadence, or voice identity.

| Config | Runs | Median WER | Adjacent repetitions |
|---|---:|---:|---:|
| A | 4 | 0.944 | 2 |
| B | 4 | 1.194 | 5 |
| C | 4 | 1.244 | 4 |
| D | 4 | 1.000 | 0 |
| D_ye | 4 | 1.000 | 0 |

Observed errors include substitutions, skipped words, and repeated fragments. The hard acceptance criterion for word preservation is not met.

Kasra/Ye-Ezafe representations are tokenizer-compatible, but broad Ezafe insertion did not restore intelligibility and sometimes increased generated length. Selected-diacritic homograph tests therefore remain experimental.

## Recommendation

**DROP MOSS FOR PERSIAN**

Reason: median screened WER remains near or above 1.0 across A/B/C/D, so the remaining failure is not explained by routing or normalization alone.
