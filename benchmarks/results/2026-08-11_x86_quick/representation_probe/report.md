# Homograph/input representation probe

Sentence target: `آن مرد پیر امروز مرد.` Expected contextual reading: `آن مَردِ پیر امروز مُرد.`

| Input representation | Unknown tokens | Audio duration | Warm TTFB | RTF | ASR screening hypothesis |
|---|---:|---:|---:|---:|---|
| Raw Persian | 0 | 3.44 s | 0.327 s | 0.758 | `این مرد که بیوهی کهی را مدز مرد.` |
| Selected diacritics | 0 | 3.12 s | 0.278 s | 0.741 | `آن مرده پیر آم روز مدد.` |
| Fully diacritized Persian | 0 | 10.80 s | 0.338 s | 0.560 | `اینو در پیر، ایندز مود. مود پیر، اینو روز، مود.` |
| Latin transliteration | 0 | 11.20 s | 0.276 s | 0.519 | `ام... ام هر بیرنو سمورت.` |

All four forms are tokenizable, which proves only vocabulary coverage. Fully diacritized Persian and Latin transliteration caused approximately three times the expected duration and severe repetition/substitution. They are rejected for production. Selected Persian diacritics are the least risky experimental representation, but they still did not produce the correct contextual sentence.

The Latin row is a transliteration acceptance probe, not a claim that it is exact GE2PE output. `Ge2peHomographAdapter` remains optional so a local Homo-GE2PE checkpoint can be tested, but the acoustic model did not demonstrate that Latin phoneme-like input is a valid Persian control channel.

