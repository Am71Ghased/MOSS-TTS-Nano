# Streaming metrics

The model receives a complete Persian sentence or semantic clause. Streaming decode occurs from generated audio-token frames; the frontend does not repeatedly synthesize 1–3 word fragments.

For a separate four-sentence D/fixed probe:

- warm TTFB: 0.296–0.410 seconds;
- RTF: 0.643–0.937;
- max wall gap between codec decode emissions: 0.116–0.316 seconds;
- max adjacent PCM boundary discontinuity score: 0.007–0.028 normalized amplitude.

Codec state is retained across emitted frames inside each generated linguistic chunk. It is reset when a new text generation starts, with an explicit pause between long-text chunks. Whether the measured wall gaps or PCM differences are audible must be checked during buffered real-time playback; this report does not label them inaudible without listening evidence.

