"""Stdlib-only failure handler; it remains usable when pip installation fails."""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-key", required=True)
    parser.add_argument("--attempt", required=True, type=int)
    parser.add_argument("--phase", required=True, choices=("glossary", "translation", "conversion"))
    parser.add_argument("--message", default="GitHub Actions setup failed")
    args = parser.parse_args()

    base = os.getenv("PERSONALSTORE_URL", "").rstrip("/")
    token = os.getenv("PERSONALSTORE_TOKEN", "")
    if not token:
        print("PERSONALSTORE_TOKEN is absent; cannot persist workflow failure")
        return 0

    task_name = f"{args.storage_key}.task.json"
    task_url = (
        f"{base}/store/{urllib.parse.quote(task_name, safe='')}"
        f"?token={urllib.parse.quote(token, safe='')}"
    )

    try:
        for _ in range(10):
            request = urllib.request.Request(
                task_url,
                headers={"User-Agent": "OffloadTranslate-Failure/1.0"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                task = json.loads(response.read().decode("utf-8"))
                etag = response.headers.get("ETag")
            if not etag:
                raise RuntimeError("PersonalStorage GET did not return an ETag")

            if (
                int(task.get("attempt", -1)) != args.attempt
                or task.get("phase") != args.phase
            ):
                return 0

            # The worker may already have persisted a more useful exception.
            if task.get("status") == "failed":
                return 0

            updated = dict(task)
            now = now_iso()
            updated.update({
                "status": "failed",
                "error": args.message[:2000],
                "message": "GitHub Actions 初始化失败",
                "updatedAt": now,
                "heartbeatAt": now,
                "worker": "github-actions",
                "stateMode": "inline",
            })
            body = json.dumps(
                {"content": json.dumps(updated, ensure_ascii=False, separators=(",", ":"))}
            ).encode("utf-8")
            post = urllib.request.Request(
                task_url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "If-Match": etag,
                    "User-Agent": "OffloadTranslate-Failure/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(post, timeout=30) as response:
                    response.read()
                return 0
            except urllib.error.HTTPError as exc:
                if exc.code == 412:
                    continue
                raise
        print("Unable to persist workflow failure (task changed too frequently)")
    except Exception as exc:
        # Do not print request URLs: they contain the PersonalStorage token.
        print(f"Unable to persist workflow failure ({type(exc).__name__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
