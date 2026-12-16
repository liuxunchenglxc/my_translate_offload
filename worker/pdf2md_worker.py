from __future__ import annotations

import argparse
import base64
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from worker.errors import StaleAttempt
from worker.pdf2md import convert_pdf_to_markdown
from worker.storage import PersonalStore

TASK_PHASE = "conversion"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def decode_b64(value: str) -> bytes:
    return base64.b64decode(value.encode("ascii"), validate=True)


def encode_b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


class Pdf2MdWorker:
    """Independent PDF2MD worker; deliberately does not start llama.cpp."""

    def __init__(self, storage_key: str, attempt: int):
        if not storage_key or "/" in storage_key or "\\" in storage_key:
            raise ValueError("Invalid storage key")
        if attempt < 1:
            raise ValueError("Attempt must be a positive integer")

        self.key = storage_key
        self.attempt = attempt
        self.store = PersonalStore()
        self.task_name = f"{self.key}.task.json"
        self.task = self.store.load_json(self.task_name)
        if not self.task:
            raise RuntimeError("Task JSON does not exist in PersonalStorage")
        if int(self.task.get("attempt", -1)) != self.attempt:
            raise StaleAttempt("This Actions run has been superseded by a newer attempt")
        if self.task.get("phase") != TASK_PHASE:
            raise StaleAttempt(
                f"Task phase is {self.task.get('phase')!r}, not {TASK_PHASE!r}"
            )

        self.github_run_id = os.getenv("GITHUB_RUN_ID", "")
        self.github_server = os.getenv("GITHUB_SERVER_URL", "https://github.com")
        self.github_repo = os.getenv("GITHUB_REPOSITORY", "")
        self.run_url = (
            f"{self.github_server}/{self.github_repo}/actions/runs/{self.github_run_id}"
            if self.github_repo and self.github_run_id
            else ""
        )

    def update(self, message: str | None = None, **fields) -> None:
        # Share one task record with Deno and use ETag compare-and-swap so a
        # superseded Actions run cannot overwrite the current attempt.
        for _ in range(10):
            current, etag = self.store.load_json_with_etag(self.task_name)
            if not current:
                raise RuntimeError("Task JSON disappeared from PersonalStorage")
            if (
                int(current.get("attempt", -1)) != self.attempt
                or current.get("phase") != TASK_PHASE
            ):
                raise StaleAttempt("This Actions run is stale; a newer attempt owns the task")

            updated = dict(current)
            updated.update(fields)
            updated["attempt"] = self.attempt
            updated["updatedAt"] = now_iso()
            updated["heartbeatAt"] = updated["updatedAt"]
            updated["worker"] = "github-actions"
            updated["stateMode"] = "inline"
            if self.run_url:
                updated["githubRunUrl"] = self.run_url
            if message is not None:
                updated["message"] = message[:500]

            if self.store.save_json_if_match(self.task_name, updated, etag):
                self.task = updated
                return

        raise RuntimeError("Task state changed too frequently; conditional update exhausted")

    def load_source(self) -> tuple[bytes, dict]:
        source = self.store.load_json(f"{self.key}.source.json", missing_ok=True)
        if source is not None:
            meta = {
                "filename": str(source.get("filename", "document.pdf")),
                "contentType": str(source.get("contentType", "application/pdf")),
                "size": int(source.get("size", -1)),
            }
            if Path(meta["filename"]).suffix.lower() != ".pdf":
                raise ValueError("PDF2MD source filename must end with .pdf")
            data = decode_b64(str(source.get("data", "")))
            if len(data) != meta["size"]:
                raise RuntimeError(f"Source document size mismatch: {len(data)} != {meta['size']}")
            return data, meta

        # Legacy compatibility for jobs uploaded before single-object storage.
        meta = self.store.load_json(f"{self.key}.source.meta.json")
        if not meta:
            raise RuntimeError("Source document metadata is missing")
        filename = str(meta.get("filename", "document.pdf"))
        if Path(filename).suffix.lower() != ".pdf":
            raise ValueError("PDF2MD source filename must end with .pdf")
        chunk_count = int(meta.get("chunkCount", -1))
        expected_size = int(meta.get("size", -1))
        if chunk_count < 1 or expected_size < 1:
            raise RuntimeError("Source document metadata is invalid")
        chunks: list[bytes] = []
        for index in range(chunk_count):
            encoded = self.store.load_text(f"{self.key}.source.{index:06d}.b64")
            if encoded is None:
                raise RuntimeError(f"Source document chunk {index} is missing")
            chunks.append(decode_b64(encoded))
        data = b"".join(chunks)
        if len(data) != expected_size:
            raise RuntimeError(f"Source document size mismatch: {len(data)} != {expected_size}")
        return data, meta

    def save_result(self, data: bytes, filename: str, mime: str) -> str:
        if len(data) > 40 * 1024 * 1024:
            raise RuntimeError("PDF2MD result exceeds the 40 MiB single-object limit")
        result_key = f"{self.key}.result.{self.attempt}.json"
        self.store.save_json(
            result_key,
            {
                "filename": filename,
                "mime": mime,
                "size": len(data),
                "data": encode_b64(data),
                "createdAt": now_iso(),
            },
        )
        return result_key

    def run(self) -> None:    def run(self) -> None:
        self.update(
            status="running",
            message="正在读取 PDF",
            progress={"completed": 0, "total": 1, "percent": 0},
        )
        source_bytes, source_meta = self.load_source()
        self.update(message="正在使用 PyMuPDF4LLM 转换 PDF")

        output, output_name, mime = convert_pdf_to_markdown(
            source_bytes,
            str(source_meta["filename"]),
        )
        if not output:
            raise RuntimeError("PDF2MD returned an empty Markdown document")

        self.update(message="Markdown 已生成，正在保存结果")
        result_storage_key = self.save_result(output, output_name, mime)
        self.update(
            status="completed",
            phase="completed",
            completedAt=now_iso(),
            resultFilename=output_name,
            resultSize=len(output),
            resultStorageKey=result_storage_key,
            message="PDF 转 Markdown 完成",
            progress={"completed": 1, "total": 1, "percent": 100},
            error=None,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="OffloadTranslate PDF2MD worker")
    parser.add_argument("--storage-key", required=True)
    parser.add_argument("--attempt", required=True, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    worker: Pdf2MdWorker | None = None
    try:
        worker = Pdf2MdWorker(args.storage_key, args.attempt)
        worker.run()
    except StaleAttempt as exc:
        print(f"Ignoring stale Actions run: {exc}", flush=True)
        return 0
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        print(detail, file=sys.stderr, flush=True)
        traceback.print_exc()
        if worker is not None:
            try:
                worker.update(
                    status="failed",
                    error=detail[:3000],
                    message="PDF 转换失败，请查看错误信息",
                )
            except StaleAttempt:
                print("Failure belongs to an obsolete attempt; not changing task state", flush=True)
            except Exception as store_exc:
                print(f"Could not write failure state to PersonalStorage: {store_exc}", file=sys.stderr)
        return 1
    finally:
        if worker is not None:
            worker.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
