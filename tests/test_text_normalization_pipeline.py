from __future__ import annotations

import unittest

from text_normalization_pipeline import prepare_tts_request_texts, resolve_text_normalization_language


class _FailIfCalledManager:
    def normalize(self, **kwargs):
        raise AssertionError(f"Persian was incorrectly routed to WeText: {kwargs}")


class _RecordingManager:
    def __init__(self) -> None:
        self.languages: list[str] = []

    def normalize(self, *, text: str, prompt_text: str, language: str):
        self.languages.append(language)
        return text, prompt_text


class TextNormalizationRoutingTests(unittest.TestCase):
    def test_persian_language_id(self) -> None:
        self.assertEqual(resolve_text_normalization_language(text="کتاب خوب من", voice=""), "fa")

    def test_english_route_is_unchanged(self) -> None:
        manager = _RecordingManager()
        prepare_tts_request_texts(
            text="This is a test.",
            enable_wetext=True,
            enable_normalize_tts_text=False,
            text_normalizer_manager=manager,
        )
        self.assertEqual(manager.languages, ["en"])

    def test_chinese_route_is_unchanged(self) -> None:
        manager = _RecordingManager()
        prepare_tts_request_texts(
            text="这是一个测试。",
            enable_wetext=True,
            enable_normalize_tts_text=False,
            text_normalizer_manager=manager,
        )
        self.assertEqual(manager.languages, ["zh"])

    def test_persian_never_calls_wetext(self) -> None:
        result = prepare_tts_request_texts(
            text="ساعت ۳:۳۰ جلسه داریم.",
            enable_wetext=True,
            enable_normalize_tts_text=True,
            text_normalizer_manager=_FailIfCalledManager(),
        )
        self.assertEqual(result["detected_language"], "fa")
        self.assertFalse(result["wetext_processing_enabled"])
        self.assertEqual(result["text"], "ساعت سه و سی دقیقه جلسه داریم.")

    def test_configuration_b_disables_custom_frontend_and_wetext(self) -> None:
        result = prepare_tts_request_texts(
            text="نسخه 2.3.1 آماده است.",
            enable_wetext=True,
            enable_normalize_tts_text=True,
            text_normalizer_manager=_FailIfCalledManager(),
            persian_frontend_mode="disabled",
        )
        self.assertEqual(result["text"], "نسخه 2.3.1 آماده است.")
        self.assertEqual(result["normalization_method"], "robust")
        self.assertFalse(result["wetext_processing_enabled"])


if __name__ == "__main__":
    unittest.main()
