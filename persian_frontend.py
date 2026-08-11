"""Persian-first text frontend for MOSS-TTS-Nano.

The module is deliberately independent from the acoustic model.  It keeps the
production Persian path isolated, has no mandatory ML dependency, and only
loads optional ONNX/GE2PE components when explicitly configured.
"""

from __future__ import annotations

import importlib.util
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

PERSIAN_LANGUAGE_ID = "fa"
ZWNJ = "\u200c"
KASRA = "\u0650"
HAMZA_ABOVE = "\u0654"

_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_PERSIAN_SPECIFIC_RE = re.compile(r"[پچژگکیۀ]\u200c?|[۰-۹]")
_ARABIC_SPECIFIC_RE = re.compile(r"[ةىؤإأئٱ]|[ًٌٍَُّْ]")
_PERSIAN_WORD_RE = re.compile(r"[\u0600-\u06ff]+(?:\u200c[\u0600-\u06ff]+)*")
_DIGIT_CLASS = "0-9۰-۹٠-٩"
_DIGITS_RE = rf"[{_DIGIT_CLASS}]"

_CHAR_TRANSLATION = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ۀ": "هٔ",
        "ة": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
    }
)
_DIGIT_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

_ONES = (
    "صفر",
    "یک",
    "دو",
    "سه",
    "چهار",
    "پنج",
    "شش",
    "هفت",
    "هشت",
    "نه",
)
_TEENS = {
    10: "ده",
    11: "یازده",
    12: "دوازده",
    13: "سیزده",
    14: "چهارده",
    15: "پانزده",
    16: "شانزده",
    17: "هفده",
    18: "هجده",
    19: "نوزده",
}
_TENS = {20: "بیست", 30: "سی", 40: "چهل", 50: "پنجاه", 60: "شصت", 70: "هفتاد", 80: "هشتاد", 90: "نود"}
_HUNDREDS = {
    100: "صد",
    200: "دویست",
    300: "سیصد",
    400: "چهارصد",
    500: "پانصد",
    600: "ششصد",
    700: "هفتصد",
    800: "هشتصد",
    900: "نهصد",
}
_SCALES = ((1_000_000_000, "میلیارد"), (1_000_000, "میلیون"), (1_000, "هزار"))
_ORDINALS = {
    1: "اول",
    2: "دوم",
    3: "سوم",
    4: "چهارم",
    5: "پنجم",
    6: "ششم",
    7: "هفتم",
    8: "هشتم",
    9: "نهم",
    10: "دهم",
    11: "یازدهم",
    12: "دوازدهم",
    13: "سیزدهم",
    14: "چهاردهم",
    15: "پانزدهم",
    16: "شانزدهم",
    17: "هفدهم",
    18: "هجدهم",
    19: "نوزدهم",
    20: "بیستم",
    30: "سی‌ام",
}
_JALALI_MONTHS = {
    1: "فروردین",
    2: "اردیبهشت",
    3: "خرداد",
    4: "تیر",
    5: "مرداد",
    6: "شهریور",
    7: "مهر",
    8: "آبان",
    9: "آذر",
    10: "دی",
    11: "بهمن",
    12: "اسفند",
}

_ABBREVIATIONS = {
    "AI": "اِی‌آی",
    "API": "اِی‌پی‌آی",
    "CPU": "سی‌پی‌یو",
    "GPU": "جی‌پی‌یو",
    "IP": "آی‌پی",
    "RAM": "رَم",
    "SQL": "اِس‌کیو‌اِل",
    "TTS": "تی‌تی‌اِس",
    "STT": "اِس‌تی‌تی",
    "ONNX": "آنِکس",
}
_PERSIAN_ABBREVIATIONS = {
    "ق.م": "قبل از میلاد",
    "ه.ش": "هجری شمسی",
    "ه‍.ش": "هجری شمسی",
    "دکتر.": "دکتر",
}

_PROTECTED_RE = re.compile(
    r"https?://\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\b(?:v)?\d+(?:\.\d+){2,}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b"
)
_SENTENCE_END = set(".!?؟!…")
_STRONG_CLAUSE = set("،,؛;:")
_CLOSERS = set('"\'”’)]}»')


class EzafePredictor(Protocol):
    def predict_word_indices(self, text: str) -> set[int]:
        """Return zero-based Persian word indices which require Ezafe."""


class HomographResolver(Protocol):
    def add_selected_diacritics(self, text: str) -> str:
        """Return Persian script with only contextually useful diacritics."""

    def phonemize(self, text: str) -> str:
        """Return the resolver's native phoneme/transliteration output."""


@dataclass(frozen=True)
class PersianFrontendOptions:
    expand_numbers: bool = True
    normalize_abbreviations: bool = True
    ezafe_representation: str = "raw"  # raw | kasra | ye_ezafe
    homograph_representation: str = "raw"  # raw | selected_diacritics | phonemes


@dataclass(frozen=True)
class PersianFrontendResult:
    raw_text: str
    normalized_text: str
    detected_language: str
    sentences: tuple[str, ...]
    stages: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)


def detect_text_language(text: str, *, ambiguous_arabic_defaults_to_persian: bool = True) -> str:
    """Detect the script route without ever mistaking Persian for Chinese.

    Arabic and Persian share most letters.  Persian-specific letters, Persian
    digits, and ZWNJ are strong signals.  Arabic-specific forms are used when
    available; otherwise this Persian-focused fork treats an ambiguous
    Arabic-script sentence as Persian.
    """

    value = str(text or "")
    if _CJK_RE.search(value):
        return "zh"
    if _ARABIC_SCRIPT_RE.search(value):
        has_persian_signal = bool(_PERSIAN_SPECIFIC_RE.search(value) or ZWNJ in value)
        has_arabic_signal = bool(_ARABIC_SPECIFIC_RE.search(value))
        if has_persian_signal or (ambiguous_arabic_defaults_to_persian and not has_arabic_signal):
            return PERSIAN_LANGUAGE_ID
        return "ar"
    if _LATIN_RE.search(value):
        return "en"
    return "und"


def is_persian_text(text: str) -> bool:
    return detect_text_language(text) == PERSIAN_LANGUAGE_ID


def unicode_codepoints(text: str, *, only_suspicious: bool = False) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for character in str(text or ""):
        codepoint = f"U+{ord(character):04X}"
        if only_suspicious and character not in {ZWNJ, "ي", "ى", "ك", KASRA, "ٔ", "٫", "٬", "٪"}:
            continue
        result.append({"character": character, "codepoint": codepoint, "name": unicodedata.name(character, "UNKNOWN")})
    return result


def _join_number_parts(parts: Iterable[str]) -> str:
    return " و ".join(part for part in parts if part)


def integer_to_persian_words(number: int) -> str:
    if number < 0:
        return "منفی " + integer_to_persian_words(-number)
    if number < 10:
        return _ONES[number]
    if number < 20:
        return _TEENS[number]
    if number < 100:
        return _join_number_parts((_TENS[(number // 10) * 10], _ONES[number % 10] if number % 10 else ""))
    if number < 1000:
        return _join_number_parts((_HUNDREDS[(number // 100) * 100], integer_to_persian_words(number % 100) if number % 100 else ""))
    if number >= 1_000_000_000_000:
        return " ".join(_ONES[int(digit)] for digit in str(number))
    parts: list[str] = []
    remainder = number
    for scale, label in _SCALES:
        value, remainder = divmod(remainder, scale)
        if value:
            parts.append(f"{integer_to_persian_words(value)} {label}")
    if remainder:
        parts.append(integer_to_persian_words(remainder))
    return _join_number_parts(parts)


def ordinal_to_persian_words(number: int) -> str:
    if number in _ORDINALS:
        return _ORDINALS[number]
    if 20 < number < 30:
        return f"بیست و {_ORDINALS[number - 20]}"
    if 30 < number < 40:
        return f"سی و {_ORDINALS[number - 30]}"
    return integer_to_persian_words(number) + "م"


def _ascii_digits(value: str) -> str:
    return value.translate(_DIGIT_TO_ASCII)


def _safe_int(value: str) -> int:
    return int(_ascii_digits(value).replace("٬", "").replace(",", ""))


def _protect_spans(text: str) -> tuple[str, list[str]]:
    protected: list[str] = []

    def replace(match: re.Match[str]) -> str:
        index = len(protected)
        protected.append(match.group(0))
        return f"___PERSIAN_PROTECTED_{index}___"

    return _PROTECTED_RE.sub(replace, text), protected


def _restore_spans(text: str, protected: Sequence[str]) -> str:
    for index, original in enumerate(protected):
        text = text.replace(f"___PERSIAN_PROTECTED_{index}___", original)
    return text


def _normalize_characters(text: str) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).translate(_CHAR_TRANSLATION)
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ").replace("\u3000", " ")
    value = re.sub(r"[\u200b\u200d\ufeff]", "", value)
    value = re.sub(r"[ \t\f\v]+", " ", value)
    value = re.sub(rf"\s*{ZWNJ}\s*", ZWNJ, value)
    value = re.sub(r" *\n+ *", "\n", value)
    return value.strip()


def _expand_abbreviations(text: str) -> str:
    for abbreviation, spoken in sorted(_PERSIAN_ABBREVIATIONS.items(), key=lambda item: len(item[0]), reverse=True):
        text = text.replace(abbreviation, spoken)
    for abbreviation, spoken in sorted(_ABBREVIATIONS.items(), key=lambda item: len(item[0]), reverse=True):
        text = re.sub(rf"(?<![A-Za-z]){re.escape(abbreviation)}(?![A-Za-z])", spoken, text, flags=re.IGNORECASE)
    return text


def _expand_named_dates(text: str) -> str:
    month_names = "|".join(re.escape(item) for item in _JALALI_MONTHS.values())
    pattern = re.compile(rf"(?<!{_DIGITS_RE})({_DIGITS_RE}{{1,2}})\s+({month_names})\s+({_DIGITS_RE}{{4}})(?!{_DIGITS_RE})")

    def replace(match: re.Match[str]) -> str:
        return f"{ordinal_to_persian_words(_safe_int(match.group(1)))} {match.group(2)} {integer_to_persian_words(_safe_int(match.group(3)))}"

    return pattern.sub(replace, text)


def _expand_numeric_dates(text: str) -> str:
    separator = r"[/\-]"
    year_first = re.compile(rf"(?<!{_DIGITS_RE})({_DIGITS_RE}{{4}}){separator}({_DIGITS_RE}{{1,2}}){separator}({_DIGITS_RE}{{1,2}})(?!{_DIGITS_RE})")
    day_first = re.compile(rf"(?<!{_DIGITS_RE})({_DIGITS_RE}{{1,2}}){separator}({_DIGITS_RE}{{1,2}}){separator}({_DIGITS_RE}{{4}})(?!{_DIGITS_RE})")

    def render(year: int, month: int, day: int) -> str:
        if 1200 <= year <= 1600 and month in _JALALI_MONTHS and 1 <= day <= 31:
            return f"{ordinal_to_persian_words(day)} {_JALALI_MONTHS[month]} {integer_to_persian_words(year)}"
        return f"سال {integer_to_persian_words(year)}، ماه {integer_to_persian_words(month)}، روز {ordinal_to_persian_words(day)}"

    text = year_first.sub(lambda match: render(_safe_int(match.group(1)), _safe_int(match.group(2)), _safe_int(match.group(3))), text)
    return day_first.sub(lambda match: render(_safe_int(match.group(3)), _safe_int(match.group(2)), _safe_int(match.group(1))), text)


def _expand_times(text: str) -> str:
    pattern = re.compile(rf"(?<!{_DIGITS_RE})({_DIGITS_RE}{{1,2}}):({_DIGITS_RE}{{2}})(?::({_DIGITS_RE}{{2}}))?(?!{_DIGITS_RE})")

    def replace(match: re.Match[str]) -> str:
        hour = _safe_int(match.group(1))
        minute = _safe_int(match.group(2))
        second = _safe_int(match.group(3)) if match.group(3) else None
        parts = [integer_to_persian_words(hour)]
        if minute:
            parts.append(integer_to_persian_words(minute) + " دقیقه")
        if second is not None and second:
            parts.append(integer_to_persian_words(second) + " ثانیه")
        return " و ".join(parts)

    return pattern.sub(replace, text)


def _decimal_to_words(raw_value: str) -> str:
    normalized = _ascii_digits(raw_value).replace("٫", ".")
    sign = ""
    if normalized.startswith("-"):
        sign = "منفی "
        normalized = normalized[1:]
    integer_part, fractional_part = normalized.split(".", 1)
    fractional_words = " ".join(_ONES[int(digit)] for digit in fractional_part)
    return f"{sign}{integer_to_persian_words(int(integer_part or '0'))} ممیز {fractional_words}"


def _expand_numbers(text: str) -> str:
    text = _expand_named_dates(text)
    text = _expand_numeric_dates(text)
    text = _expand_times(text)
    decimal_pattern = rf"-?{_DIGITS_RE}+(?:[٫.]{_DIGITS_RE}+)"
    text = re.sub(rf"({decimal_pattern})\s*[٪%]", lambda match: _decimal_to_words(match.group(1)) + " درصد", text)
    text = re.sub(rf"(-?{_DIGITS_RE}+(?:[٬,]{_DIGITS_RE}{{3}})*)\s*[٪%]", lambda match: integer_to_persian_words(_safe_int(match.group(1))) + " درصد", text)
    text = re.sub(decimal_pattern, lambda match: _decimal_to_words(match.group(0)), text)
    integer_pattern = re.compile(rf"(?<![{_DIGIT_CLASS}A-Za-z_])-?{_DIGITS_RE}+(?:[٬,]{_DIGITS_RE}{{3}})*(?![{_DIGIT_CLASS}A-Za-z_])")
    return integer_pattern.sub(lambda match: integer_to_persian_words(_safe_int(match.group(0))), text)


def _normalize_punctuation(text: str) -> str:
    value = text.translate(str.maketrans({"?": "؟", "؛": "؛", ";": "؛", ",": "،", "٪": " درصد"}))
    value = re.sub(r"(?:\.{3,}|…+)", "…", value)
    value = re.sub(r"[؟?]{2,}", "؟", value)
    value = re.sub(r"[!！]{2,}", "!", value)
    value = re.sub(r"[،,]{2,}", "،", value)
    value = re.sub(r"\s+([،؛.!؟])", r"\1", value)
    value = re.sub(r"([،؛.!؟])(?=[^\s\n،؛.!؟])", r"\1 ", value)
    value = re.sub(r"[ \t]{2,}", " ", value)
    value = re.sub(r" *\n+ *", "\n", value)
    return value.strip()


def segment_persian_sentences(text: str) -> list[str]:
    value = str(text or "").strip()
    if not value:
        return []
    sentences: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(value):
        character = value[index]
        current.append(character)
        if character in _SENTENCE_END or character == "\n":
            lookahead = index + 1
            while lookahead < len(value) and value[lookahead] in _CLOSERS:
                current.append(value[lookahead])
                lookahead += 1
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []
            while lookahead < len(value) and value[lookahead].isspace():
                lookahead += 1
            index = lookahead
            continue
        index += 1
    tail = "".join(current).strip()
    if tail:
        sentences.append(tail)
    return sentences


def _ensure_terminal_punctuation(text: str) -> str:
    value = str(text or "").strip()
    if not value:
        return value
    probe = value.rstrip('"\'”’)]}» ')
    if probe and probe[-1] not in _SENTENCE_END:
        value += "."
    return value


def normalize_persian_for_tts(
    text: str,
    *,
    expand_numbers: bool = True,
    normalize_abbreviations: bool = True,
) -> str:
    """Conservatively normalize Persian while preserving Persian script/ZWNJ."""

    value = _normalize_characters(text)
    if not value:
        return ""
    value, protected = _protect_spans(value)
    if normalize_abbreviations:
        value = _expand_abbreviations(value)
    if expand_numbers:
        value = _expand_numbers(value)
    value = _restore_spans(value, protected)
    value = _normalize_punctuation(value)
    sentences = [_ensure_terminal_punctuation(sentence) for sentence in segment_persian_sentences(value)]
    return " ".join(sentence for sentence in sentences if sentence).strip()


def _persian_word_spans(text: str) -> list[re.Match[str]]:
    return list(_PERSIAN_WORD_RE.finditer(text))


def _mark_word_ezafe(word: str, representation: str) -> str:
    if representation == "raw" or not word:
        return word
    if word.endswith((KASRA, HAMZA_ABOVE)):
        return word
    if representation == "ye_ezafe" and word.endswith("ه"):
        return word + HAMZA_ABOVE
    return word + KASRA


def apply_ezafe_predictions(text: str, word_indices: Iterable[int], *, representation: str = "kasra") -> str:
    if representation not in {"raw", "kasra", "ye_ezafe"}:
        raise ValueError(f"Unsupported Ezafe representation: {representation}")
    selected = set(int(index) for index in word_indices)
    spans = _persian_word_spans(text)
    if not selected or not spans:
        return text
    pieces: list[str] = []
    cursor = 0
    for index, span in enumerate(spans):
        pieces.append(text[cursor : span.start()])
        word = span.group(0)
        pieces.append(_mark_word_ezafe(word, representation) if index in selected else word)
        cursor = span.end()
    pieces.append(text[cursor:])
    return "".join(pieces)


class EzafeOnnxPredictor:
    """Quantized ONNX adapter for ``abreza/persian-ezafe-albert``."""

    def __init__(self, model_dir: str | Path, *, thread_count: int = 1) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise RuntimeError("Ezafe ONNX requires numpy, onnxruntime, and transformers.") from exc
        root = Path(model_dir).expanduser().resolve()
        if (root / "quantized").is_dir():
            root = root / "quantized"
        model_path = root / "model_quantized.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(f"Ezafe ONNX model not found: {model_path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(thread_count))
        options.inter_op_num_threads = 1
        self._np = np
        self.tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True, use_fast=True)
        if not getattr(self.tokenizer, "is_fast", False):
            raise RuntimeError("Ezafe alignment requires the fast tokenizer with offset mappings.")
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])

    def predict_word_indices(self, text: str) -> set[int]:
        words = _persian_word_spans(text)
        if not words:
            return set()
        encoded = self.tokenizer(str(text), return_offsets_mapping=True, return_tensors="np", truncation=True)
        feeds = {
            item.name: self._np.asarray(encoded[item.name], dtype=self._np.int64)
            for item in self.session.get_inputs()
            if item.name in encoded
        }
        logits = self.session.run(None, feeds)[0]
        labels = self._np.asarray(logits).argmax(axis=-1)[0].tolist()
        offsets = encoded["offset_mapping"][0].tolist()
        selected: set[int] = set()
        for label, (start, end) in zip(labels, offsets, strict=True):
            if int(label) != 1 or int(end) <= int(start):
                continue
            for word_index, word in enumerate(words):
                if int(start) < word.end() and int(end) > word.start():
                    selected.add(word_index)
                    break
        return selected


class RuleBasedPersianHomographResolver:
    """Very small, transparent fallback for selected high-value homographs.

    It is intentionally conservative.  Unknown contexts remain untouched and
    can be handed to an external GE2PE adapter for experiments.
    """

    _MAN_HINTS = {"آن", "این", "یک", "هر", "مردِ"}
    _DIED_HINTS = {"امروز", "دیروز", "ناگهان", "سرانجام", "دیشب"}

    def add_selected_diacritics(self, text: str) -> str:
        spans = _persian_word_spans(text)
        if not spans:
            return text
        replacements: dict[int, str] = {}
        words = [span.group(0) for span in spans]
        for index, word in enumerate(words):
            previous = words[index - 1] if index else ""
            following = words[index + 1] if index + 1 < len(words) else ""
            if word == "مرد":
                if previous in self._DIED_HINTS or (index == len(words) - 1 and previous not in self._MAN_HINTS):
                    replacements[index] = "مُرد"
                elif previous in self._MAN_HINTS or following in {"پیر", "جوان", "خوب", "بزرگ"}:
                    replacements[index] = "مَرد"
            elif word == "علم":
                if following in {"دانش", "فناوری", "پزشکی"}:
                    replacements[index] = "عِلم"
                elif following in {"ایران", "کشور"} or previous in {"پرچم", "حامل"}:
                    replacements[index] = "عَلَم"
            elif word == "کرم":
                if following in {"پوست", "مرطوب‌کننده", "ضدآفتاب"}:
                    replacements[index] = "کِرِم"
                elif following in {"خاکی", "ابریشم"} or previous in {"یک", "این"}:
                    replacements[index] = "کِرم"
        if not replacements:
            return text
        output: list[str] = []
        cursor = 0
        for index, span in enumerate(spans):
            output.append(text[cursor : span.start()])
            output.append(replacements.get(index, span.group(0)))
            cursor = span.end()
        output.append(text[cursor:])
        return "".join(output)

    def phonemize(self, text: str) -> str:
        raise RuntimeError("The rule-based resolver only emits selected Persian diacritics.")


class Ge2peHomographAdapter:
    """Optional local adapter for Sharif-SLPL/GE2PE or Homo-GE2PE.

    The model emits Latin-like phonemes.  Callers must benchmark those tokens
    against the MOSS tokenizer before selecting ``phonemes`` for synthesis.
    """

    def __init__(self, ge2pe_py: str | Path, model_path: str | Path) -> None:
        module_path = Path(ge2pe_py).expanduser().resolve()
        spec = importlib.util.spec_from_file_location("moss_persian_ge2pe", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load GE2PE module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._model = module.GE2PE(model_path=str(Path(model_path).expanduser().resolve()))

    def add_selected_diacritics(self, text: str) -> str:
        raise RuntimeError("GE2PE returns phonemes, not safely aligned Persian diacritics.")

    def phonemize(self, text: str) -> str:
        output = self._model.generate([str(text)], use_rules=True)
        if not output:
            raise RuntimeError("GE2PE returned no output.")
        return str(output[0])


def run_persian_frontend(
    text: str,
    *,
    options: PersianFrontendOptions | None = None,
    ezafe_predictor: EzafePredictor | None = None,
    homograph_resolver: HomographResolver | None = None,
) -> PersianFrontendResult:
    resolved = options or PersianFrontendOptions()
    detected = detect_text_language(text)
    if detected != PERSIAN_LANGUAGE_ID:
        return PersianFrontendResult(
            raw_text=str(text or ""),
            normalized_text=str(text or ""),
            detected_language=detected,
            sentences=tuple(segment_persian_sentences(str(text or ""))),
            warnings=("Persian frontend skipped because detected language is not fa.",),
        )
    stages = ["persian_normalize"]
    warnings: list[str] = []
    normalized = normalize_persian_for_tts(
        text,
        expand_numbers=resolved.expand_numbers,
        normalize_abbreviations=resolved.normalize_abbreviations,
    )
    metadata: dict[str, object] = {}
    if resolved.ezafe_representation != "raw":
        if ezafe_predictor is None:
            warnings.append("Ezafe stage requested but no predictor was configured.")
        else:
            indices = sorted(ezafe_predictor.predict_word_indices(normalized))
            metadata["ezafe_word_indices"] = indices
            normalized = apply_ezafe_predictions(normalized, indices, representation=resolved.ezafe_representation)
            stages.append(f"ezafe:{resolved.ezafe_representation}")
    if resolved.homograph_representation != "raw":
        if homograph_resolver is None:
            warnings.append("Homograph stage requested but no resolver was configured.")
        elif resolved.homograph_representation == "selected_diacritics":
            normalized = homograph_resolver.add_selected_diacritics(normalized)
            stages.append("homograph:selected_diacritics")
        elif resolved.homograph_representation == "phonemes":
            normalized = homograph_resolver.phonemize(normalized)
            stages.append("homograph:phonemes")
        else:
            raise ValueError(f"Unsupported homograph representation: {resolved.homograph_representation}")
    return PersianFrontendResult(
        raw_text=str(text or ""),
        normalized_text=normalized,
        detected_language=detected,
        sentences=tuple(segment_persian_sentences(normalized)),
        stages=tuple(stages),
        warnings=tuple(warnings),
        metadata=metadata,
    )


def _split_on_boundaries(text: str, boundaries: set[str]) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    for character in str(text or ""):
        current.append(character)
        if character in boundaries:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _fallback_word_chunks(text: str, token_counter: Callable[[str], int], max_tokens: int) -> list[str]:
    tokens = re.findall(r"\S+", text)
    chunks: list[str] = []
    current: list[str] = []
    for token in tokens:
        candidate = " ".join((*current, token))
        if current and token_counter(candidate) > max_tokens:
            # Explicit Ezafe marks indicate a dependency; prefer carrying the
            # head word into the next chunk when possible.
            if current[-1].endswith((KASRA, HAMZA_ABOVE)) and len(current) > 1:
                dependency_chain: list[str] = []
                while len(current) > 1 and current[-1].endswith((KASRA, HAMZA_ABOVE)):
                    dependency_chain.insert(0, current.pop())
                chunks.append(" ".join(current))
                current = [*dependency_chain, token]
            else:
                chunks.append(" ".join(current))
                current = [token]
        else:
            current.append(token)
    if current:
        chunks.append(" ".join(current))
    return [chunk for chunk in chunks if chunk]


def phrase_aware_persian_chunks(text: str, *, token_counter: Callable[[str], int], max_tokens: int = 75) -> list[str]:
    """Chunk Persian on linguistic boundaries, using token count as a ceiling."""

    safe_max = max(1, int(max_tokens))
    normalized = str(text or "").strip()
    if not normalized:
        return []
    sentence_candidates = segment_persian_sentences(normalized) or [normalized]
    atomic: list[str] = []
    conjunction = re.compile(r"\s+(?=(?:اما|ولی|چون|زیرا|اگر|وقتی|که|و)\s+)")
    for sentence in sentence_candidates:
        if token_counter(sentence) <= safe_max:
            atomic.append(sentence)
            continue
        clauses = _split_on_boundaries(sentence, _STRONG_CLAUSE)
        for clause in clauses:
            if token_counter(clause) <= safe_max:
                atomic.append(clause)
                continue
            phrase_parts = [part.strip() for part in conjunction.split(clause) if part.strip()]
            if len(phrase_parts) > 1:
                for phrase in phrase_parts:
                    if token_counter(phrase) <= safe_max:
                        atomic.append(phrase)
                    else:
                        atomic.extend(_fallback_word_chunks(phrase, token_counter, safe_max))
            else:
                atomic.extend(_fallback_word_chunks(clause, token_counter, safe_max))
    chunks: list[str] = []
    current = ""
    for part in atomic:
        candidate = part if not current else f"{current} {part}"
        if current and token_counter(candidate) > safe_max:
            chunks.append(current)
            current = part
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks
