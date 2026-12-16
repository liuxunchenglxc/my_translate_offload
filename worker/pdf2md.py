from __future__ import annotations

import tempfile
from pathlib import Path

MARKDOWN_MIME = "text/markdown; charset=utf-8"


def convert_pdf_to_markdown(data: bytes, filename: str) -> tuple[bytes, str, str]:
    """Convert a PDF with the established PyMuPDF4LLM invocation.

    OCR selection remains PyMuPDF4LLM's default automatic behavior. This call
    intentionally mirrors my_pymupdf_end2end/pdf2md.py; no custom OCR callback
    or OCR override is supplied.
    """
    if not data:
        raise ValueError("PDF 文件为空")
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError("PDF2MD 只接受 .pdf 文件")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="offload-pdf2md-", suffix=".pdf", delete=False
        ) as temp:
            temp.write(data)
            temp.flush()
            temp_path = Path(temp.name)

        import pymupdf4llm

        markdown = pymupdf4llm.to_markdown(
            str(temp_path),
            footer=False,
            header=False,
            embed_images=False,
        )
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    if not isinstance(markdown, str):
        raise RuntimeError("PyMuPDF4LLM 返回了非文本结果")
    if not markdown.strip():
        raise RuntimeError("PDF 未提取到有效内容，未生成 Markdown")

    output_name = f"{Path(filename).stem}.md"
    return markdown.encode("utf-8"), output_name, MARKDOWN_MIME
