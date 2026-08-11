from __future__ import annotations

import unittest

from persian_frontend import (
    KASRA,
    PersianFrontendOptions,
    RuleBasedPersianHomographResolver,
    apply_ezafe_predictions,
    detect_text_language,
    integer_to_persian_words,
    normalize_persian_for_tts,
    phrase_aware_persian_chunks,
    run_persian_frontend,
    segment_persian_sentences,
)


class _FixedEzafePredictor:
    def __init__(self, indices: set[int]) -> None:
        self.indices = indices

    def predict_word_indices(self, text: str) -> set[int]:
        del text
        return set(self.indices)


class PersianFrontendTests(unittest.TestCase):
    def test_language_detection(self) -> None:
        self.assertEqual(detect_text_language("می‌خواهم برنامه را ببینم."), "fa")
        self.assertEqual(detect_text_language("سلام من"), "fa")
        self.assertEqual(detect_text_language("اللغة العربية جميلةة"), "ar")
        self.assertEqual(detect_text_language("这是中文。"), "zh")
        self.assertEqual(detect_text_language("This is English."), "en")

    def test_arabic_characters_are_mapped(self) -> None:
        self.assertEqual(normalize_persian_for_tts("كتاب يكي است."), "کتاب یکی است.")

    def test_zwnj_is_preserved_and_surrounding_spaces_removed(self) -> None:
        actual = normalize_persian_for_tts("می ‌ خواهم برنامه ‌ ام را ببینم")
        self.assertEqual(actual, "می‌خواهم برنامه‌ام را ببینم.")

    def test_safe_whitespace_normalization(self) -> None:
        self.assertEqual(normalize_persian_for_tts("این   یک\tآزمون است"), "این یک آزمون است.")

    def test_persian_and_arabic_digits(self) -> None:
        self.assertEqual(normalize_persian_for_tts("۳ کتاب و ٤ دفتر داریم."), "سه کتاب و چهار دفتر داریم.")

    def test_time_expansion(self) -> None:
        self.assertEqual(normalize_persian_for_tts("ساعت ۳:۳۰ جلسه داریم."), "ساعت سه و سی دقیقه جلسه داریم.")

    def test_named_jalali_date_expansion(self) -> None:
        self.assertEqual(
            normalize_persian_for_tts("در تاریخ ۲۵ مرداد ۱۴۰۵ گزارش آماده می‌شود."),
            "در تاریخ بیست و پنجم مرداد یک هزار و چهارصد و پنج گزارش آماده می‌شود.",
        )

    def test_numeric_jalali_date_expansion(self) -> None:
        self.assertEqual(
            normalize_persian_for_tts("تاریخ ۱۴۰۵/۰۵/۲۵ است."),
            "تاریخ بیست و پنجم مرداد یک هزار و چهارصد و پنج است.",
        )

    def test_percentage_and_decimal_expansion(self) -> None:
        self.assertEqual(normalize_persian_for_tts("پیشرفت ۱۲٫۵٪ است."), "پیشرفت دوازده ممیز پنج درصد است.")

    def test_abbreviation_expansion(self) -> None:
        self.assertEqual(normalize_persian_for_tts("CPU و API آماده‌اند."), "سی‌پی‌یو و اِی‌پی‌آی آماده‌اند.")

    def test_punctuation_normalization(self) -> None:
        self.assertEqual(normalize_persian_for_tts("آماده‌ای???  بله..."), "آماده‌ای؟ بله…")

    def test_sentence_segmentation(self) -> None:
        self.assertEqual(segment_persian_sentences("سلام. خوبی؟ بله!"), ["سلام.", "خوبی؟", "بله!"])

    def test_integer_words(self) -> None:
        self.assertEqual(integer_to_persian_words(1405), "یک هزار و چهارصد و پنج")
        self.assertEqual(integer_to_persian_words(-21), "منفی بیست و یک")

    def test_ezafe_kasra(self) -> None:
        self.assertEqual(apply_ezafe_predictions("کتاب خوب من", {0, 1}), f"کتاب{KASRA} خوب{KASRA} من")

    def test_ye_ezafe_only_changes_heh_ending(self) -> None:
        self.assertEqual(apply_ezafe_predictions("خانه بزرگ", {0}, representation="ye_ezafe"), "خانهٔ بزرگ")

    def test_frontend_optional_ezafe_stage(self) -> None:
        result = run_persian_frontend(
            "کتاب خوب من",
            options=PersianFrontendOptions(ezafe_representation="kasra"),
            ezafe_predictor=_FixedEzafePredictor({0, 1}),
        )
        self.assertEqual(result.normalized_text, "کتابِ خوبِ من.")
        self.assertIn("ezafe:kasra", result.stages)

    def test_contextual_mard_homograph(self) -> None:
        resolver = RuleBasedPersianHomographResolver()
        self.assertEqual(resolver.add_selected_diacritics("آن مرد پیر امروز مرد."), "آن مَرد پیر امروز مُرد.")

    def test_phrase_chunking_preserves_zwnj_word(self) -> None:
        text = "می‌خواهم برنامه‌ام را دوباره بررسی کنم، ولی اکنون وقت کافی ندارم."
        chunks = phrase_aware_persian_chunks(text, token_counter=lambda item: len(item.split()), max_tokens=5)
        self.assertTrue(chunks)
        self.assertTrue(all("می‌" not in chunk or "می‌خواهم" in chunk for chunk in chunks))
        self.assertEqual(" ".join(chunks).replace(" ،", "،"), text)

    def test_chunking_avoids_explicit_ezafe_head_split(self) -> None:
        chunks = phrase_aware_persian_chunks(
            "این کتابِ خوبِ من روی میز است.",
            token_counter=lambda item: len(item.split()),
            max_tokens=3,
        )
        self.assertNotEqual(chunks[0].split()[-1], "کتابِ")


if __name__ == "__main__":
    unittest.main()

