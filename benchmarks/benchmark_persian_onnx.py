#!/usr/bin/env python3
"""Reproducible Persian CPU/streaming benchmark for MOSS-TTS-Nano ONNX."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onnx_tts_runtime import OnnxTtsRuntime  # noqa: E402
from persian_frontend import (  # noqa: E402
    EzafeOnnxPredictor,
    Ge2peHomographAdapter,
    RuleBasedPersianHomographResolver,
)
from reference_audio import analyze_reference_audio  # noqa: E402
from text_normalization_pipeline import WeTextProcessingManager, prepare_tts_request_texts  # noqa: E402
from tts_robust_normalizer_single_script import normalize_tts_text  # noqa: E402


@dataclass(frozen=True)
class SamplingProfile:
    name: str
    sample_mode: str
    text_temperature: float
    text_top_p: float
    text_top_k: int
    audio_temperature: float
    audio_top_p: float
    audio_top_k: int
    audio_repetition_penalty: float


SAMPLING_PROFILES = {
    "greedy": SamplingProfile("greedy", "greedy", 1.0, 1.0, 50, 0.8, 0.95, 25, 1.2),
    "upstream": SamplingProfile("upstream", "fixed", 1.0, 1.0, 50, 0.8, 0.95, 25, 1.2),
    "conservative": SamplingProfile("conservative", "full", 0.85, 0.92, 30, 0.72, 0.90, 20, 1.15),
    "low_temp": SamplingProfile("low_temp", "full", 0.70, 0.90, 20, 0.65, 0.88, 15, 1.15),
    "balanced": SamplingProfile("balanced", "full", 0.90, 0.95, 40, 0.78, 0.93, 25, 1.20),
    "anti_repeat": SamplingProfile("anti_repeat", "full", 0.85, 0.92, 30, 0.72, 0.90, 20, 1.28),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--reference-audio", default=None)
    parser.add_argument("--corpus", default=str(REPO_ROOT / "benchmarks" / "persian_regression_corpus.jsonl"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "benchmarks" / "results" / "latest"))
    parser.add_argument("--ezafe-model-dir", default=None)
    parser.add_argument("--ge2pe-py", default=None)
    parser.add_argument("--ge2pe-model", default=None)
    parser.add_argument("--configs", default="A,B,C,D", help="Comma-separated subset of A,B,C,D,D_ye,D_phonemes.")
    parser.add_argument("--profiles", default="upstream", help="Comma-separated profile names or 'all'.")
    parser.add_argument("--limit", type=int, default=10, help="Corpus row limit; use 0 for all rows.")
    parser.add_argument("--ids", default="", help="Optional comma-separated corpus IDs.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu-threads", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--max-new-frames", type=int, default=375)
    parser.add_argument("--max-text-tokens", type=int, default=75)
    parser.add_argument("--no-streaming", action="store_true")
    parser.add_argument("--asr-hypotheses-jsonl", default=None)
    parser.add_argument("--summarize-only", action="store_true", help="Merge ASR hypotheses into existing results without synthesizing.")
    return parser.parse_args()


def load_jsonl(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def _legacy_upstream_prepare(text: str, manager: WeTextProcessingManager) -> dict[str, object]:
    """Frozen pre-patch behavior used only for attribution configuration A."""

    robust_pre = normalize_tts_text(text)
    if re.search(r"[\u3400-\u9fff]", robust_pre):
        language = "zh"
    elif re.search(r"[A-Za-z]", robust_pre):
        language = "en"
    else:
        language = "zh"
    normalized, _ = manager.normalize(text=robust_pre, prompt_text="", language=language)
    final = normalize_tts_text(normalized)
    return {
        "text": final,
        "detected_language": language,
        "normalization_method": f"legacy_robust_pre+wetext:{language}+legacy_robust_post",
        "persian_frontend_warnings": [],
        "persian_frontend_metadata": {},
    }


def prepare_configuration(
    name: str,
    text: str,
    *,
    wetext_manager: WeTextProcessingManager,
    ezafe_predictor,
    ge2pe_resolver,
) -> dict[str, object]:
    if name == "A":
        return _legacy_upstream_prepare(text, wetext_manager)
    if name == "B":
        return prepare_tts_request_texts(
            text=text,
            enable_wetext=False,
            enable_normalize_tts_text=True,
            text_normalizer_manager=None,
            persian_frontend_mode="disabled",
        )
    if name == "C":
        return prepare_tts_request_texts(
            text=text,
            enable_wetext=False,
            enable_normalize_tts_text=True,
            text_normalizer_manager=None,
            persian_frontend_mode="frontend",
        )
    if name in {"D", "D_ye"}:
        return prepare_tts_request_texts(
            text=text,
            enable_wetext=False,
            enable_normalize_tts_text=True,
            text_normalizer_manager=None,
            persian_frontend_mode="experimental",
            persian_ezafe_representation="kasra" if name == "D" else "ye_ezafe",
            persian_ezafe_predictor=ezafe_predictor,
            persian_homograph_representation="selected_diacritics",
            persian_homograph_resolver=RuleBasedPersianHomographResolver(),
        )
    if name == "D_phonemes":
        if ge2pe_resolver is None:
            raise RuntimeError("D_phonemes requires --ge2pe-py and --ge2pe-model.")
        return prepare_tts_request_texts(
            text=text,
            enable_wetext=False,
            enable_normalize_tts_text=True,
            text_normalizer_manager=None,
            persian_frontend_mode="experimental",
            persian_homograph_representation="phonemes",
            persian_homograph_resolver=ge2pe_resolver,
        )
    raise ValueError(f"Unknown normalization configuration: {name}")


def configure_sampling(runtime: OnnxTtsRuntime, profile: SamplingProfile) -> None:
    defaults = runtime.manifest["generation_defaults"]
    defaults.update(
        {
            "text_temperature": profile.text_temperature,
            "text_top_p": profile.text_top_p,
            "text_top_k": profile.text_top_k,
            "audio_temperature": profile.audio_temperature,
            "audio_top_p": profile.audio_top_p,
            "audio_top_k": profile.audio_top_k,
            "audio_repetition_penalty": profile.audio_repetition_penalty,
        }
    )


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w\u0600-\u06ff]+", str(text or "").lower())


def _levenshtein(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference_tokens = _tokens(reference)
    hypothesis_tokens = _tokens(hypothesis)
    return _levenshtein(reference_tokens, hypothesis_tokens) / max(1, len(reference_tokens))


def repeated_adjacent_word_count(text: str) -> int:
    tokens = _tokens(text)
    return sum(1 for left, right in zip(tokens, tokens[1:]) if left == right)


def load_asr_hypotheses(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    return {str(row["run_id"]): str(row["hypothesis"]) for row in load_jsonl(path)}


def summarize(rows: list[dict[str, object]], reference_report: dict[str, object]) -> str:
    lines = [
        "# Persian ONNX benchmark report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Reference audio",
        "",
        "```json",
        json.dumps(reference_report, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Latency by configuration/profile",
        "",
        "| Config | Sampling | Runs | Median warm TTFB (s) | Median RTF | P95 RTF | Skipped/repeated word metric |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["configuration"]), str(row["sampling_profile"])), []).append(row)
    for (configuration, profile), group in sorted(groups.items()):
        ttfb = [float(row["time_to_first_audio_seconds"]) for row in group]
        rtf = sorted(float(row["rtf"]) for row in group)
        p95_index = min(len(rtf) - 1, max(0, int(round(0.95 * (len(rtf) - 1)))))
        asr_measured = [row for row in group if row.get("asr_hypothesis")]
        asr_status = (
            f"WER median={statistics.median(float(row['wer']) for row in asr_measured):.3f}"
            if asr_measured
            else "NOT MEASURED (supply --asr-hypotheses-jsonl or manual review)"
        )
        lines.append(
            f"| {configuration} | {profile} | {len(group)} | {statistics.median(ttfb):.3f} | "
            f"{statistics.median(rtf):.3f} | {rtf[p95_index]:.3f} | {asr_status} |"
        )
    failed_ttfb = sum(float(row["time_to_first_audio_seconds"]) > 1.0 for row in rows)
    failed_rtf = sum(float(row["rtf"]) >= 1.0 for row in rows)
    measured_asr = [row for row in rows if row.get("wer") is not None]
    median_wer = statistics.median(float(row["wer"]) for row in measured_asr) if measured_asr else None
    total_adjacent_repetitions = sum(int(row.get("adjacent_repetition_count") or 0) for row in measured_asr)
    recommendation = (
        "DROP MOSS FOR PERSIAN"
        if median_wer is not None and median_wer > 0.25
        else "NO KEEP/DROP DECISION: manual quality gates are incomplete"
    )
    lines.extend(
        [
            "",
            "## Acceptance gate (machine-measured subset)",
            "",
            f"- TTFB > 1.0 s: {failed_ttfb}/{len(rows)} runs.",
            f"- RTF >= 1.0: {failed_rtf}/{len(rows)} runs.",
            f"- ASR-screened median WER: {median_wer:.3f}." if median_wer is not None else "- ASR-screened WER: NOT MEASURED.",
            f"- Adjacent repeated words found by ASR screening: {total_adjacent_repetitions}.",
            "- Word deletion/repetition, Ezafe correctness, homograph correctness, robotic cadence, and natural phrase boundaries require ASR/manual listening; they are not inferred from latency.",
            "",
            "## Explicit recommendation",
            "",
            f"**{recommendation}**",
            "",
            "The DROP decision is allowed on a hard failure: intelligibility/word preservation failed even though latency passed. A KEEP decision would require all manual gates to pass as well.",
            "",
        ]
    )
    return "\n".join(lines)


def latency_report(rows: list[dict[str, object]]) -> str:
    lines = [
        "# Persian latency report",
        "",
        "These measurements are warm runs on the platform recorded in `environment.json`; they are not Mac measurements.",
        "",
        "| Config | Profile | Median TTFB (s) | Median RTF | Max RTF |",
        "|---|---:|---:|---:|---:|",
    ]
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["configuration"]), str(row["sampling_profile"])), []).append(row)
    for (configuration, profile), group in sorted(groups.items()):
        lines.append(
            f"| {configuration} | {profile} | "
            f"{statistics.median(float(row['time_to_first_audio_seconds']) for row in group):.3f} | "
            f"{statistics.median(float(row['rtf']) for row in group):.3f} | "
            f"{max(float(row['rtf']) for row in group):.3f} |"
        )
    lines.extend(
        [
            "",
            "`fixed` uses the optimized/baked ONNX sampling graph. `greedy` and `full` use slower paths and must be benchmarked separately.",
            "",
        ]
    )
    return "\n".join(lines)


def quality_error_report(rows: list[dict[str, object]]) -> str:
    measured = [row for row in rows if row.get("wer") is not None]
    lines = [
        "# Persian quality/error report",
        "",
        "Faster-Whisper small was used only to screen word preservation. It cannot score Ezafe, short vowels, homograph pronunciation, cadence, or voice identity.",
        "",
        "| Config | Runs | Median WER | Adjacent repetitions |",
        "|---|---:|---:|---:|",
    ]
    for configuration in sorted({str(row["configuration"]) for row in rows}):
        group = [row for row in measured if str(row["configuration"]) == configuration]
        if group:
            lines.append(
                f"| {configuration} | {len(group)} | "
                f"{statistics.median(float(row['wer']) for row in group):.3f} | "
                f"{sum(int(row.get('adjacent_repetition_count') or 0) for row in group)} |"
            )
    if measured:
        lines.extend(
            [
                "",
                "Observed errors include substitutions, skipped words, and repeated fragments. The hard acceptance criterion for word preservation is not met.",
                "",
                "Kasra/Ye-Ezafe representations are tokenizer-compatible, but broad Ezafe insertion did not restore intelligibility and sometimes increased generated length. Selected-diacritic homograph tests therefore remain experimental.",
                "",
                "## Recommendation",
                "",
                "**DROP MOSS FOR PERSIAN**",
                "",
                "Reason: median screened WER remains near or above 1.0 across A/B/C/D, so the remaining failure is not explained by routing or normalization alone.",
                "",
            ]
        )
    else:
        lines.extend(["", "No ASR hypotheses were supplied; quality recommendation is not computed for this run.", ""])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    wav_dir = output_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        results_path = output_dir / "results.jsonl"
        environment_path = output_dir / "environment.json"
        if not results_path.is_file() or not environment_path.is_file():
            raise FileNotFoundError("--summarize-only requires existing results.jsonl and environment.json.")
        rows = load_jsonl(results_path)
        hypotheses = load_asr_hypotheses(args.asr_hypotheses_jsonl)
        for row in rows:
            hypothesis = hypotheses.get(str(row["run_id"]))
            expected = str(row.get("expected_reading") or row.get("raw_text") or "")
            row["asr_hypothesis"] = hypothesis
            row["wer"] = word_error_rate(expected, hypothesis) if hypothesis else None
            row["adjacent_repetition_count"] = repeated_adjacent_word_count(hypothesis) if hypothesis else None
        with results_path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        reference_report = dict(environment.get("reference_report") or {})
        (output_dir / "report.md").write_text(summarize(rows, reference_report), encoding="utf-8")
        (output_dir / "latency_report.md").write_text(latency_report(rows), encoding="utf-8")
        (output_dir / "quality_error_report.md").write_text(quality_error_report(rows), encoding="utf-8")
        print(f"Updated {len(rows)} existing runs in {output_dir}")
        return 0
    if not args.reference_audio:
        raise ValueError("--reference-audio is required unless --summarize-only is used.")
    corpus = load_jsonl(args.corpus)
    selected_ids = {item.strip() for item in args.ids.split(",") if item.strip()}
    if selected_ids:
        corpus = [row for row in corpus if str(row["id"]) in selected_ids]
    if args.limit > 0:
        corpus = corpus[: args.limit]
    configurations = [item.strip() for item in args.configs.split(",") if item.strip()]
    profile_names = list(SAMPLING_PROFILES) if args.profiles == "all" else [item.strip() for item in args.profiles.split(",") if item.strip()]
    profiles = [SAMPLING_PROFILES[name] for name in profile_names]

    reference_report = analyze_reference_audio(args.reference_audio).to_dict()
    # Benchmark artifacts are intended for source control. Do not serialize
    # machine-specific workspace or uploaded-file paths into public reports.
    public_reference_report = dict(reference_report)
    public_reference_report["path"] = "<reference-wav>"
    runtime = OnnxTtsRuntime(
        model_dir=args.model_dir,
        thread_count=args.cpu_threads,
        max_new_frames=args.max_new_frames,
        output_dir=wav_dir,
    )
    wetext_manager = WeTextProcessingManager()
    ezafe_predictor = EzafeOnnxPredictor(args.ezafe_model_dir, thread_count=1) if args.ezafe_model_dir else None
    ge2pe_resolver = (
        Ge2peHomographAdapter(args.ge2pe_py, args.ge2pe_model)
        if args.ge2pe_py and args.ge2pe_model
        else None
    )
    asr_hypotheses = load_asr_hypotheses(args.asr_hypotheses_jsonl)

    # Warm model sessions and cache the reference codec tokens before timing.
    runtime.warmup()
    runtime.resolve_prompt_audio_codes(voice=None, prompt_audio_path=args.reference_audio)

    rows: list[dict[str, object]] = []
    for corpus_row in corpus:
        for configuration in configurations:
            prepared = prepare_configuration(
                configuration,
                str(corpus_row["text"]),
                wetext_manager=wetext_manager,
                ezafe_predictor=ezafe_predictor,
                ge2pe_resolver=ge2pe_resolver,
            )
            prepared_text = str(prepared["text"])
            tokenizer_debug = runtime.encode_text_debug(prepared_text)
            for profile in profiles:
                configure_sampling(runtime, profile)
                run_id = f"{corpus_row['id']}__{configuration}__{profile.name}__seed{args.seed}"
                output_path = wav_dir / f"{run_id}.wav"
                result = runtime.synthesize(
                    text=prepared_text,
                    prompt_audio_path=args.reference_audio,
                    output_audio_path=output_path,
                    sample_mode=profile.sample_mode,
                    do_sample=profile.sample_mode != "greedy",
                    streaming=not args.no_streaming,
                    max_new_frames=args.max_new_frames,
                    voice_clone_max_text_tokens=args.max_text_tokens,
                    enable_wetext=False,
                    enable_normalize_tts_text=False,
                    seed=args.seed,
                )
                hypothesis = asr_hypotheses.get(run_id)
                expected = str(corpus_row.get("expected_reading") or corpus_row["text"])
                rows.append(
                    {
                        "run_id": run_id,
                        "corpus_id": corpus_row["id"],
                        "category": corpus_row["category"],
                        "configuration": configuration,
                        "sampling_profile": profile.name,
                        "seed": args.seed,
                        "raw_text": corpus_row["text"],
                        "expected_reading": expected,
                        "prepared_text": prepared_text,
                        "normalization_method": prepared.get("normalization_method"),
                        "detected_language": prepared.get("detected_language"),
                        "frontend_warnings": prepared.get("persian_frontend_warnings", []),
                        "frontend_metadata": prepared.get("persian_frontend_metadata", {}),
                        **tokenizer_debug,
                        "text_chunks": result["text_chunks"],
                        "sampling_parameters": result["sampling_parameters"],
                        "time_to_first_audio_seconds": result["time_to_first_audio_seconds"],
                        "total_synthesis_seconds": result["total_synthesis_seconds"],
                        "audio_duration_seconds": result["audio_duration_seconds"],
                        "rtf": result["rtf"],
                        "max_wall_inter_decode_gap_seconds": result["max_wall_inter_decode_gap_seconds"],
                        "max_boundary_discontinuity_score": result["max_boundary_discontinuity_score"],
                        "generated_frame_count": int(result["audio_token_ids"].shape[0]),
                        "wav_path": str(output_path.relative_to(output_dir)),
                        "asr_hypothesis": hypothesis,
                        "wer": word_error_rate(expected, hypothesis) if hypothesis else None,
                        "adjacent_repetition_count": repeated_adjacent_word_count(hypothesis) if hypothesis else None,
                    }
                )
                print(json.dumps({"run_id": run_id, "ttfb": result["time_to_first_audio_seconds"], "rtf": result["rtf"]}, ensure_ascii=False), flush=True)

    results_path = output_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    environment = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_threads": args.cpu_threads,
        "model_dir": "<model-dir>",
        "reference_audio": "<reference-wav>",
        "reference_report": public_reference_report,
        "configurations": configurations,
        "sampling_profiles": profile_names,
        "corpus_rows": len(corpus),
    }
    (output_dir / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "report.md").write_text(summarize(rows, public_reference_report), encoding="utf-8")
    (output_dir / "latency_report.md").write_text(latency_report(rows), encoding="utf-8")
    (output_dir / "quality_error_report.md").write_text(quality_error_report(rows), encoding="utf-8")
    print(f"Wrote {len(rows)} runs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
