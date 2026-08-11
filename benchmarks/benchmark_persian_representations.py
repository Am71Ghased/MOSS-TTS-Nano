#!/usr/bin/env python3
"""A/B raw, selected, fully diacritized, and transliterated MOSS inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onnx_tts_runtime import OnnxTtsRuntime  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--reference-audio", required=True)
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "benchmarks" / "results" / "representation_probe"))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()

    probes = [
        json.loads(line)
        for line in (REPO_ROOT / "benchmarks" / "persian_representation_probe.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = OnnxTtsRuntime(model_dir=args.model_dir, thread_count=args.cpu_threads, max_new_frames=250, output_dir=output_dir)
    runtime.warmup()
    runtime.resolve_prompt_audio_codes(voice=None, prompt_audio_path=args.reference_audio)
    rows = []
    for probe in probes:
        output_path = output_dir / f"{probe['id']}__seed{args.seed}.wav"
        result = runtime.synthesize(
            text=probe["text"],
            prompt_audio_path=args.reference_audio,
            output_audio_path=output_path,
            sample_mode="fixed",
            do_sample=True,
            streaming=True,
            max_new_frames=250,
            enable_wetext=False,
            enable_normalize_tts_text=False,
            seed=args.seed,
        )
        row = {
            **probe,
            **runtime.encode_text_debug(probe["text"]),
            "time_to_first_audio_seconds": result["time_to_first_audio_seconds"],
            "rtf": result["rtf"],
            "audio_duration_seconds": result["audio_duration_seconds"],
            "generated_frame_count": int(result["audio_token_ids"].shape[0]),
            "max_wall_inter_decode_gap_seconds": result["max_wall_inter_decode_gap_seconds"],
            "max_boundary_discontinuity_score": result["max_boundary_discontinuity_score"],
            "wav_path": output_path.name,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

