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

    def test_worker_stores_source_result_and_state_as_single_objects(self):
        class FakeStore:
            def __init__(self):
                source = b"%PDF-source"
                self.files = {
                    "job.task.json": {"attempt": 3, "phase": "conversion", "taskType": "pdf2md"},
                    "job.source.json": {
                        "filename": "paper.pdf",
                        "contentType": "application/pdf",
                        "size": len(source),
                        "data": base64.b64encode(source).decode("ascii"),
                    },
                }
                self.versions = {name: 1 for name in self.files}

            def load_json(self, name, missing_ok=False):
                value = self.files.get(name)
                if value is None and not missing_ok:
                    raise FileNotFoundError(name)
                return value

            def load_json_with_etag(self, name):
                value = self.load_json(name)
                return value, str(self.versions[name])

            def save_json_if_match(self, name, value, etag):
                if str(self.versions[name]) != etag:
                    return False
                self.files[name] = value
                self.versions[name] += 1
                return True

            def save_json(self, name, value):
                self.files[name] = value
                self.versions[name] = self.versions.get(name, 0) + 1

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
        task = store.files["job.task.json"]
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["phase"], "completed")
        self.assertEqual(task["resultFilename"], "paper.md")
        self.assertEqual(task["resultStorageKey"], "job.result.3.json")
        self.assertEqual(task["stateMode"], "inline")
        result = store.files["job.result.3.json"]
        self.assertEqual(base64.b64decode(result["data"]), b"# Result")
        self.assertEqual(result["size"], len(b"# Result"))
        self.assertFalse(any(".state.json" in name for name in store.files))
        worker.store.close()

    def test_old_attempt_cannot_update_task_state(self):
        class FakeStore:
            def __init__(self):
                self.files = {
                    "job.task.json": {"attempt": 4, "phase": "conversion"}
                }
                self.version = 1

            def load_json(self, name, missing_ok=False):
                value = self.files.get(name)
                if value is None and not missing_ok:
                    raise FileNotFoundError(name)
                return value

            def load_json_with_etag(self, name):
                return self.load_json(name), str(self.version)

            def save_json_if_match(self, name, value, etag):
                if etag != str(self.version):
                    return False
                self.files[name] = value
                self.version += 1
                return True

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
