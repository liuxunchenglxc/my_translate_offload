# OffloadTranslate · GitHub Actions repository

This directory is the **GitHub repository root**. Copy its contents (including `.github/`) to a new GitHub repository. The Deno server lives separately in the sibling `server/` directory of the ZIP.

## Execution model

1. The Deno server uploads the complete source document as one Base64-backed `<storage_key>.source.json` object and writes `<storage_key>.task.json`.
2. The server uses a PAT to dispatch `glossary.yml` with `storage_key` and `attempt` inputs.
3. The workflow checks out this repository. `worker/llama_runtime.py` downloads the current `ggml-org/llama.cpp` Ubuntu x64 release asset, downloads the GGUF model, starts `llama-server` on `127.0.0.1:18080`, and waits for `/health`.
4. `worker/worker.py` reads the task record and document from PersonalStorage. The glossary workflow stores a JSON glossary and changes task status to `awaiting_confirmation`.
5. After a human confirms the glossary in the browser, Deno writes the approved glossary, increments `attempt`, and dispatches `translate.yml`.
6. The translation worker updates the same task JSON with ETag compare-and-swap, stores its resumable segment map in one `<storage_key>.translation.<attempt>.json` checkpoint, assembles the result, and saves one Base64-backed `<storage_key>.result.<attempt>.json` object.
7. The independent `pdf2md.yml` workflow runs `worker/pdf2md_worker.py` and creates a Markdown result without starting llama.cpp or downloading a translation model.

No external llama.cpp URL or inference service is used. The llama-server process is local to the Actions runner and listens only on loopback.

## Required GitHub repository secrets

| Secret | Meaning |
|---|---|
| `PERSONALSTORE_TOKEN` | PersonalStorage API token used by the Python worker |
| `PERSONALSTORE_URL` | Optional override; |

The Deno server needs its own PAT; it is **not** placed in this worker repository. Do not add the Deno PAT to Actions secrets.

## Optional GitHub repository variables

| Variable | Default | Meaning |
|---|---|---|
| `HF_ENDPOINT` | `https://huggingface.co` | Hugging Face endpoint or mirror |
| `MODEL_REPO` | `tencent/Hy-MT3-7B-GGUF` | Official Tencent Hy-MT3 7B GGUF repository |
| `MODEL_FILE` | `Hy-MT3-7B-Q4_K_M.gguf` | Official Q4_K_M model file (about 5.15 GB) |
| `MODEL_CONTEXT` | `8192` | llama.cpp context length |
| `MODEL_THREADS` | `4` | CPU inference threads |
| `MODEL_SHA256` | empty | Optional SHA-256 pin; set only after independently verifying the exact GGUF file |
| `LLAMA_VERSION` | latest release | Pin an exact llama.cpp release tag if needed |

The defaults use Tencent's official `tencent/Hy-MT3-7B-GGUF` Q4_K_M file (`Hy-MT3-7B-Q4_K_M.gguf`, about 5.15 GB). The official model card does not publish a SHA-256 digest, so `MODEL_SHA256` is empty by default; set it only after independently verifying the exact file. The downloader still checks the completed transfer size when the server provides Content-Length/Content-Range. The model can be overridden by setting `MODEL_REPO` and `MODEL_FILE`; this changes model acquisition, not the execution topology. The workflows cache the GGUF and llama.cpp binary separately. The model cache key includes the repository, filename and optional digest/version marker, so switching from the former Hunyuan Instruct model produces a cache miss. Cache eviction is controlled by GitHub; a cache miss simply downloads the files again.

## Hy-MT3 inference behavior

The worker uses Tencent Hy-MT3-7B's translation-task prompt format. It sends a single `user` message and does not add a `system` message, because the official model card states that Hy-MT3 has no default system prompt. For 1.8B/7B, the request uses the documented sampler settings: `temperature=0.7`, `top_p=0.6`, `top_k=20`, `repetition_penalty=1.05`, with at most 4096 generated tokens. Glossary entries are injected as translation pairs using Tencent's terminology-intervention prompt pattern. Source/target language names are passed as full language names, following the official prompt examples.

The local `llama-server` is started with `--jinja` so that the GGUF chat template is applied. The workflow resolves the latest llama.cpp release; the fallback tag is `b12937`. The default context length is 8192 tokens, matching Hy-MT3's documented context length.

## Automated and local tests

The `tests.yml` workflow runs on pushes to `main`, pull requests, and manual dispatch. It checks Python compilation and runs the offline unit tests; it does not download the model or call PersonalStorage.

Run the same checks locally:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m compileall -q worker tests
```

The tests do not download a multi-gigabyte model. A full integration run is performed by dispatching one of the workflows after configuring PersonalStorage secrets.

## Worker behavior and recovery

- `attempt` is a monotonically increasing fencing token. Deno and Workers update the same `<key>.task.json` using PersonalStorage ETag conditional writes. The store atomically rejects stale `If-Match` versions with HTTP 412, so a late old runner cannot overwrite a newer attempt.
- The translation checkpoint is one JSON object per attempt, containing completed block indexes and translated text. A retry seeds its new checkpoint from the previous attempt; old per-segment checkpoints are still readable for migration.
- The Actions job timeout is 350 minutes. Deno's watchdog and the browser recovery path re-dispatch tasks after six hours without a heartbeat.
- Ordinary setup or worker-step failures write a failure state when the PersonalStorage secret is available. A hard job timeout may terminate the runner before its final failure step can write; in that case the task remains stale and the six-hour watchdog can re-dispatch it.
- `concurrency` groups are keyed by the opaque storage key and do not cancel an already running task.

## PDF to Markdown (separate workflow)

The `pdf2md.yml` workflow accepts a PDF task with `phase: conversion` and runs `worker/pdf2md_worker.py`. It saves `<original-stem>.md` in one attempt-scoped result JSON object.

The conversion deliberately preserves the established `my_pymupdf_end2end` invocation:

    pymupdf4llm.to_markdown(pdf_path, footer=False, header=False, embed_images=False)

No custom OCR callback or OCR override is passed. PyMuPDF4LLM retains its default automatic OCR behavior. The workflow installs Tesseract with Simplified Chinese, Traditional Chinese and English language data, plus the Python OCR/runtime packages used by the reference PDF2MD project.

The generated Markdown can be submitted to the existing translation workflow. The direct PDF translation path in `worker/document.py` is unchanged and remains text extraction only.

## Supported translation documents

- `.txt`: translated text output.
- `.md` / `.markdown`: translated Markdown; fenced code blocks, inline code, URLs, and link destinations are protected where possible.
- `.docx`: translated DOCX output. Paragraphs, tables and paragraph styles are retained; complex mixed formatting within a paragraph is simplified to the first run's style.
- `.pdf`: direct translation uses text extraction only; use the separate PDF2MD workflow for the established automatic OCR and Markdown conversion path.

## Important runtime notes

GitHub-hosted standard runners are CPU runners. The model is loaded in 4-bit GGUF form; context and thread counts are deliberately conservative. Model and llama.cpp binaries are downloaded on a fresh runner unless the runner's own cache already contains them. The runner's job timeout is shorter than six hours so the server's retry threshold does not intentionally overlap a still-running job.


## Single-object PersonalStorage layout

New tasks use a small number of objects rather than 40 KiB storage fragments:

- `<key>.task.json`: the single task state, including the current attempt, progress, heartbeat and result metadata.
- `<key>.source.json`: source filename, MIME type, byte size and Base64 content.
- `<key>.glossary.json`: the user-confirmed glossary.
- `<key>.translation.<attempt>.json`: one checkpoint JSON containing completed indexes and translated segments.
- `<key>.result.<attempt>.json`: result metadata and Base64 content.

The Deno server's default upload limit remains 20 MiB. A single generated result is limited to 40 MiB so its Base64 representation stays within PersonalStorage's 128 MiB request limit. Existing tasks created with the previous chunked layout remain readable; new writes use the single-object layout.


## Single-object PersonalStorage format

New jobs use a compact object layout:

- `<key>.task.json`: the one authoritative task state, including status, phase, progress, heartbeat, error and attempt.
- `<key>.source.json`: source filename, MIME type, byte size and Base64 content.
- `<key>.glossary.<attempt>.json`: generated glossary for the glossary attempt; Deno later stores the approved glossary at `<key>.glossary.json`.
- `<key>.translation.<attempt>.json`: one checkpoint containing completed indexes and translated text.
- `<key>.result.<attempt>.json`: result filename, MIME type, byte size and Base64 content.

The default source upload limit in the Deno server is 20 MiB. Results are limited to 40 MiB before Base64 encoding. PersonalStorage accepts request bodies up to 128 MiB.

The PersonalStorage deployment must support SHA-256 ETags on GET and atomic `If-Match` conditional POST writes. Deploy the PersonalStorage update before deploying the matching Deno server and worker changes. Existing chunked tasks and attempt sidecars remain readable for migration; new tasks use the single-object format.
