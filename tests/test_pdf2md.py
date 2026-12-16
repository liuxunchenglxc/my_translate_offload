from __future__ import annotations

import base64
import sys
import types
import unittest
from unittest.mock import patch

from worker.errors import StaleAttempt
from worker.pdf2md import convert_pdf_to_markdown
from worker.pdf2md_worker import Pdf2MdWorker


class Pdf2MdConversionTests(unittest.TestCase):
    def test_uses_the_original_pymupdf4llm_call_without_custom_ocr_options(self):
        captured = {}
        fake_module = types.SimpleNamespace()

        def fake_to_markdown(path, **kwargs):
            captured["path"] = path
            captured["kwargs"] = kwargs
            with open(path, "rb") as source:
                captured["data"] = source.read()
            return "# Extracted\n\nPDF content"

        fake_module.to_markdown = fake_to_markdown
        with patch.dict(sys.modules, {"pymupdf4llm": fake_module}):
            output, filename, mime = convert_pdf_to_markdown(b"%PDF-test", "paper.pdf")

        self.assertEqual(captured["data"], b"%PDF-test")
        self.assertEqual(
            captured["kwargs"],
            {"footer": False, "header": False, "embed_images": False},
        )
        self.assertEqual(output, b"# Extracted\n\nPDF content")
        self.assertEqual(filename, "paper.md")
        self.assertEqual(mime, "text/markdown; charset=utf-8")

    def test_rejects_empty_or_non_pdf_filename(self):
        with self.assertRaisesRegex(ValueError, "为空"):
            convert_pdf_to_markdown(b"", "paper.pdf")
        with self.assertRaisesRegex(ValueError, r"\.pdf"):
            convert_pdf_to_markdown(b"bytes", "paper.docx")

    def test_rejects_empty_extraction(self):
        fake_module = types.SimpleNamespace(to_markdown=lambda *args, **kwargs: " \n")
        with patch.dict(sys.modules, {"pymupdf4llm": fake_module}):
            with self.assertRaisesRegex(RuntimeError, "未提取到有效内容"):
                convert_pdf_to_markdown(b"%PDF-test", "paper.pdf")


class Pdf2MdWorkerTests(unittest.TestCase):
    def test_worker_stores_markdown_as_attempt_scoped_result(self):
        class FakeStore:
            def __init__(self):
                source = b"%PDF-source"
                self.files = {
                    "job.task.json": {"attempt": 3, "phase": "conversion", "taskType": "pdf2md"},
                    "job.source.meta.json": {
                        "filename": "paper.pdf",
                        "size": len(source),
                        "chunkCount": 1,
                    },
                    "job.source.000000.b64": base64.b64encode(source).decode("ascii"),
                }

            def load_json(self, name, missing_ok=False):
                value = self.files.get(name)
                if value is None and not missing_ok:
                    raise FileNotFoundError(name)
                return value

            def load_text(self, name, missing_ok=False):
                value = self.files.get(name)
                if value is None and not missing_ok:
                    raise FileNotFoundError(name)
                return value

            def save_json(self, name, value):
                self.files[name] = value

            def save_text(self, name, value):
                self.files[name] = value

            def close(self):
                pass

        store = FakeStore()
        with patch("worker.pdf2md_worker.PersonalStore", return_value=store):
            worker = Pdf2MdWorker("job", 3)
            with patch(
                "worker.pdf2md_worker.convert_pdf_to_markdown",
                return_value=(b"# Result", "paper.md", "text/markdown; charset=utf-8"),
            ) as convert:
                worker.run()

        convert.assert_called_once_with(b"%PDF-source", "paper.pdf")
        self.assertEqual(store.files["job.task.json"]["phase"], "conversion")
        state = store.files["job.attempt.3.state.json"]
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["phase"], "completed")
        self.assertEqual(state["resultFilename"], "paper.md")
        self.assertEqual(state["resultStorageKey"], "job.result.3")
        self.assertEqual(
            base64.b64decode(store.files["job.result.3.000000.b64"]),
            b"# Result",
        )
        self.assertEqual(store.files["job.result.3.meta.json"]["chunkCount"], 1)
        worker.store.close()

    def test_old_attempt_cannot_update_task_state(self):
        class FakeStore:
            def __init__(self):
                self.files = {
                    "job.task.json": {"attempt": 4, "phase": "conversion"}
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
        with patch("worker.pdf2md_worker.PersonalStore", return_value=store):
            worker = Pdf2MdWorker("job", 4)
            store.files["job.task.json"]["attempt"] = 5
            with self.assertRaises(StaleAttempt):
                worker.update(status="running")
            worker.store.close()


if __name__ == "__main__":
    unittest.main()
