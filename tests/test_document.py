import io
import json
import unittest
from unittest.mock import patch

from worker.errors import StaleAttempt
from worker.worker import TaskWorker
from worker.document import _text_blocks, _split_long_paragraph
from worker.model import LocalChatModel
from worker.worker import validate_extractable_content


class DocumentTests(unittest.TestCase):
    def test_text_blocks_reconstruct_source(self):
        source = "Title\n\nParagraph one.\n\nParagraph two.\n"
        blocks = _text_blocks(source, markdown=False)
        self.assertEqual("".join(block["text"] for block in blocks), source)

    def test_crlf_paragraphs_reconstruct_source(self):
        source = "Title\r\n\r\nParagraph one.\r\n\r\nParagraph two.\r\n"
        blocks = _text_blocks(source, markdown=False)
        self.assertEqual("".join(block["text"] for block in blocks), source)
        separators = [block for block in blocks if not block["translate"]]
        self.assertGreaterEqual(len(separators), 2)

    def test_markdown_fence_is_fixed(self):
        source = "# Heading\n\n```python\nprint('hello')\n```\n\nText."
        blocks = _text_blocks(source, markdown=True)
        self.assertEqual("".join(block["text"] for block in blocks), source)
        code = [block for block in blocks if block["text"].startswith("```")]
        self.assertEqual(len(code), 1)
        self.assertFalse(code[0]["translate"])

    def test_long_split_reconstructs_source(self):
        source = ("First sentence. Second sentence. " * 200) + "End."
        parts = _split_long_paragraph(source, 300)
        self.assertTrue(all(len(part) <= 300 for part in parts))
        self.assertEqual("".join(parts), source)

    def test_model_translation_preserves_outer_whitespace(self):
        model = LocalChatModel()
        model.chat = lambda *args, **kwargs: "translated text"
        translated = model.translate("\n  source text  \n", "简体中文", "English", [])
        self.assertEqual(translated, "\n  translated text  \n")

    def test_translation_prompt_uses_hy_mt3_native_instruction_and_glossary_format(self):
        model = LocalChatModel()
        captured = {}
        def fake_chat(prompt, **kwargs):
            captured["prompt"] = prompt
            return "译文"
        model.chat = fake_chat
        model.translate(
            "A source sentence about sleep.",
            "简体中文",
            "English",
            [{"source": "sleep", "target": "睡眠"}],
        )
        self.assertIn("参考下面的翻译：", captured["prompt"])
        self.assertIn("sleep 翻译成 睡眠", captured["prompt"])
        self.assertIn("原文语言：英语。", captured["prompt"])
        self.assertIn("将以下文本翻译为简体中文", captured["prompt"])
        self.assertIn("只需要输出翻译后的结果", captured["prompt"])

    def test_english_target_uses_official_english_prompt_style(self):
        model = LocalChatModel()
        captured = {}
        def fake_chat(prompt, **kwargs):
            captured["prompt"] = prompt
            return "translated text"
        model.chat = fake_chat
        model.translate("测试文本", "English", "简体中文", [])
        self.assertIn("Translate the following text into English.", captured["prompt"])
        self.assertIn("Source language: Simplified Chinese.", captured["prompt"])
        self.assertIn("Only output the translated result", captured["prompt"])

    def test_chat_uses_user_only_message_and_official_hy_mt3_parameters(self):
        payload = {"choices": [{"message": {"content": "translated text"}}]}
        response = io.BytesIO(json.dumps(payload).encode("utf-8"))
        model = LocalChatModel()
        with patch("worker.model.urllib.request.urlopen", return_value=response) as urlopen:
            self.assertEqual(
                model.chat("Translate this.", max_tokens=256),
                "translated text",
            )
        request = urlopen.call_args.args[0]
        sent = json.loads(request.data.decode("utf-8"))
        self.assertEqual(
            sent["messages"],
            [{"role": "user", "content": "Translate this."}],
        )
        self.assertEqual(sent["temperature"], 0.7)
        self.assertEqual(sent["top_p"], 0.6)
        self.assertEqual(sent["top_k"], 20)
        self.assertEqual(sent["repetition_penalty"], 1.05)
        self.assertEqual(sent["max_tokens"], 256)

    def test_legacy_think_answer_wrapper_is_removed_only_as_a_full_wrapper(self):
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "<think>internal</think><answer>译文</answer>"
                    }
                }
            ]
        }
        response = io.BytesIO(json.dumps(payload).encode("utf-8"))
        model = LocalChatModel()
        with patch("worker.model.urllib.request.urlopen", return_value=response):
            self.assertEqual(model.chat("Translate this."), "译文")


    def test_worker_writes_attempt_sidecar_not_server_record(self):
        class FakeStore:
            def __init__(self):
                self.files = {
                    "task-key.task.json": {
                        "attempt": 2,
                        "phase": "translation",
                        "status": "queued",
                    }
                }
            def load_json(self, name, missing_ok=False):
                value = self.files.get(name)
                if value is None and not missing_ok:
                    raise FileNotFoundError(name)
                return value
            def save_json(self, name, value):
                self.files[name] = value
            def close(self):
                pass

        store = FakeStore()
        with patch("worker.worker.PersonalStore", return_value=store):
            worker = TaskWorker("task-key", 2, "translation")
            worker.update(status="running", message="test heartbeat")
            self.assertEqual(store.files["task-key.task.json"]["status"], "queued")
            self.assertEqual(
                store.files["task-key.attempt.2.state.json"]["status"],
                "running",
            )
            store.files["task-key.task.json"]["attempt"] = 3
            with self.assertRaises(StaleAttempt):
                worker.update(status="running")
            worker.store.close()

    def test_image_only_pdf_is_rejected(self):
        document = {"format": "pdf_text", "blocks": [{"text": "---", "translate": False}]}
        with self.assertRaisesRegex(RuntimeError, "不执行 OCR"):
            validate_extractable_content(document)

    def test_markdown_code_only_document_is_allowed(self):
        document = {"format": "markdown", "blocks": [{"text": "```\ncode\n```", "translate": False}]}
        validate_extractable_content(document)


if __name__ == "__main__":
    unittest.main()
