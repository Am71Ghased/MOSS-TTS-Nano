#!/usr/bin/env python3
"""Create optional ASR hypotheses for deletion/repetition screening.

ASR is only a screening metric.  It cannot judge Ezafe, short vowels,
homograph pronunciation, naturalness, or speaker similarity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from faster_whisper import WhisperModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="small")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--compute-type", default="int8")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    wav_paths = sorted(Path(args.wav_dir).glob("*.wav"))
    model = WhisperModel(
        args.model,
        device="cpu",
        compute_type=args.compute_type,
        cpu_threads=max(1, int(args.cpu_threads)),
    )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for wav_path in wav_paths:
            segments, info = model.transcribe(
                str(wav_path),
                language="fa",
                beam_size=5,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            hypothesis = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
            row = {
                "run_id": wav_path.stem,
                "hypothesis": hypothesis,
                "language": info.language,
                "language_probability": info.language_probability,
                "asr_model": args.model,
                "warning": "ASR screening does not score Ezafe, vowel quality, homograph reading, cadence, or voice identity.",
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

