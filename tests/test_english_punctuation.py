"""Unit tests for the output.english_punctuation option and punctuation conversion."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


def _install_safe_stubs() -> None:
    """Install safe stub modules for hardware/UI libraries when absent or to block real hooks."""
    if "sounddevice" not in sys.modules:
        sd_stub = types.ModuleType("sounddevice")
        sd_stub.RawInputStream = MagicMock()
        sd_stub.query_devices = MagicMock(return_value=[])
        sys.modules["sounddevice"] = sd_stub

    if "keyboard" not in sys.modules:
        kb_stub = types.ModuleType("keyboard")
        kb_stub.write = MagicMock(side_effect=AssertionError("real keyboard.write must be mocked"))
        kb_stub.wait = MagicMock(side_effect=AssertionError("real keyboard.wait must be mocked"))
        kb_stub.add_hotkey = MagicMock()
        kb_stub.remove_hotkey = MagicMock()
        kb_stub.unhook_all = MagicMock()
        sys.modules["keyboard"] = kb_stub


_install_safe_stubs()

import main as cli_main  # noqa: E402
from app import config as app_config  # noqa: E402
from app import output as app_output  # noqa: E402
from app.transcribe import TranscriptionResult, TranscriptionWorker  # noqa: E402


class TestEnglishPunctuationConversion(unittest.TestCase):
    def _convert(self, text: str) -> str:
        from app.punctuation import to_english_punctuation

        return to_english_punctuation(text)

    def test_basic_chinese_punctuation_mapping(self) -> None:
        source = "你好，世界！请问：这是什么？苹果、香蕉；括号（测试）【备注】《书名》“引用”‘单引’～"
        expected = '你好,世界!请问:这是什么?苹果,香蕉;括号(测试)[备注]<书名>"引用"\'单引\'~'
        self.assertEqual(self._convert(source), expected)

    def test_ellipsis_and_em_dash(self) -> None:
        source = "嗯……让我想想——好了。单省略号…和单破折号—。"
        expected = "嗯...让我想想--好了.单省略号...和单破折号-."
        self.assertEqual(self._convert(source), expected)

    def test_corner_brackets_and_fullwidth_ascii(self) -> None:
        source = "「标题」与『副题』，版本１．０－测试／示例。"
        expected = '"标题"与\'副题\',版本１.０-测试/示例.'
        self.assertEqual(self._convert(source), expected)

    def test_preserves_decimals_versions_and_time(self) -> None:
        source = "当前版本 v1.6.3，圆周率约 3.14，现在时间是 12:30。"
        expected = "当前版本 v1.6.3,圆周率约 3.14,现在时间是 12:30."
        self.assertEqual(self._convert(source), expected)

    def test_preserves_urls_and_converts_adjacent_punctuation(self) -> None:
        source = "请访问https://example.com/docs?a=1&b=2#sec，或查看 www.vocotype.com/guide（最新）。"
        expected = "请访问https://example.com/docs?a=1&b=2#sec,或查看 www.vocotype.com/guide(最新)."
        self.assertEqual(self._convert(source), expected)

    def test_preserves_inline_code_and_fenced_code_blocks(self) -> None:
        source = (
            "先调用 `print(\"你好，世界。\")`，再看示例：\n"
            "```python\n"
            "msg = \"你好，世界。\"\n"
            "data = {\"a\": 1}\n"
            "```\n"
            "执行成功！"
        )
        expected = (
            "先调用 `print(\"你好，世界。\")`,再看示例:\n"
            "```python\n"
            "msg = \"你好，世界。\"\n"
            "data = {\"a\": 1}\n"
            "```\n"
            "执行成功!"
        )
        self.assertEqual(self._convert(source), expected)

    def test_empty_and_idempotent(self) -> None:
        self.assertEqual(self._convert(""), "")
        sample = "你好，世界！访问 https://example.com，或运行 `foo('你好，')`。"
        once = self._convert(sample)
        twice = self._convert(once)
        self.assertEqual(once, twice)


class TestConfigAndPipelineIntegration(unittest.TestCase):
    def test_default_config_is_backward_compatible_and_isolated(self) -> None:
        cfg1 = app_config.load_config(None)
        self.assertFalse(cfg1["output"]["english_punctuation"])
        cfg1["output"]["english_punctuation"] = True
        cfg2 = app_config.load_config(None)
        self.assertFalse(cfg2["output"]["english_punctuation"])

    def test_load_config_from_json_enables_english_punctuation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            cfg_path.write_text(
                json.dumps({"output": {"english_punctuation": True, "method": "clipboard"}}),
                encoding="utf-8",
            )
            cfg = app_config.load_config(str(cfg_path))
            self.assertTrue(cfg["output"]["english_punctuation"])
            self.assertEqual(cfg["output"]["method"], "clipboard")
            self.assertFalse(cfg["output"]["append_newline"])

    def test_transcription_worker_init_and_dispatch_respects_config(self) -> None:
        for enabled, expected_text in [(False, "你好，世界。"), (True, "你好,世界.")]:
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg_path = Path(tmpdir) / "config.json"
                log_dir = Path(tmpdir) / "logs"
                cfg_path.write_text(
                    json.dumps(
                        {
                            "backend": "volcengine",
                            "volcengine": {"app_key": "k", "access_key": "s"},
                            "output": {"english_punctuation": enabled},
                            "logging": {"dir": str(log_dir), "level": "INFO"},
                        }
                    ),
                    encoding="utf-8",
                )

                captured: list[TranscriptionResult] = []
                with patch("app.transcribe.AudioCapture"), patch(
                    "app.volcengine_asr.VolcengineASRClient"
                ):
                    worker = TranscriptionWorker(
                        config_path=str(cfg_path),
                        on_result=captured.append,
                    )
                    try:
                        worker._dispatch_result(
                            {
                                "success": True,
                                "text": "你好，世界。",
                                "raw_text": "你好世界",
                                "duration": 1.2,
                                "confidence": 0.95,
                            },
                            inference_latency=0.1,
                        )
                    finally:
                        worker.cleanup()

                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0].text, expected_text)
                self.assertEqual(captured[0].raw_text, "你好世界")

    def test_type_text_mocked_respects_english_punctuation(self) -> None:
        with patch.object(app_output, "_type_with_keyboard", return_value=True) as mock_kb, patch.object(
            app_output, "_try_clipboard_injection", side_effect=AssertionError("unexpected clipboard")
        ), patch.object(
            app_output, "_type_with_unicode", side_effect=AssertionError("unexpected unicode")
        ), patch.object(
            app_output, "SendInput", side_effect=AssertionError("unexpected SendInput")
        ):
            app_output.type_text("你好，世界。", append_newline=False, method="type")
            app_output.type_text(
                "你好，世界。",
                append_newline=True,
                method="type",
                english_punctuation=True,
            )

            self.assertEqual(mock_kb.call_args_list[0].args[0], "你好，世界。")
            self.assertEqual(mock_kb.call_args_list[1].args[0], "你好,世界.\r\n")

    def test_main_result_handler_forwards_english_punctuation(self) -> None:
        worker = MagicMock()
        worker.transcription_stats = {"completed": 1, "submitted": 1, "pending": 0}
        result = TranscriptionResult(
            text="现在是 12:30，请打开 https://example.com。",
            raw_text="现在是 12:30 请打开 https://example.com",
            duration=1.0,
            inference_latency=0.2,
            confidence=0.9,
        )

        with patch.object(cli_main, "type_text") as mock_type_text:
            handler_default = cli_main._make_result_handler("auto", False, worker)
            handler_default(result)
            mock_type_text.assert_called_with(
                "现在是 12:30，请打开 https://example.com。",
                append_newline=False,
                method="auto",
                english_punctuation=False,
            )

            mock_type_text.reset_mock()
            handler_en = cli_main._make_result_handler(
                "clipboard",
                True,
                worker,
                english_punctuation=True,
            )
            handler_en(result)
            mock_type_text.assert_called_with(
                "现在是 12:30,请打开 https://example.com.",
                append_newline=True,
                method="clipboard",
                english_punctuation=True,
            )


if __name__ == "__main__":
    unittest.main()
