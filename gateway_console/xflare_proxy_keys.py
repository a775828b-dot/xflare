# SPDX-License-Identifier: Apache-2.0
"""Local API proxy keys and metadata-only usage accounting for XFlare Ops Console (:8000 / :8100).

Zero external dependencies (Python 3.10+ stdlib only).
Request and response bodies are NEVER stored or logged — only metadata
(timestamp, key_id, path, model, HTTP status, elapsed_s, usage tokens).
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time

DEFAULT_KEY_DIR = Path(os.environ.get("XFLARE_KEY_DIR", "/data1/xflare-console/run/keys"))
VALID_DAYS = (0, 1, 7, 30, 90)
MAX_REQUESTS = 100_000_000
KEY_PREFIX = "xfk_"
_SAFE_KEY_NAME_RE = re.compile(r"^[\w ._:()/-]{1,40}$")


def _chmod_600(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _atomic_write_secret(path: Path, secret_text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(
        str(path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(secret_text)
    _chmod_600(path)


class ProxyKeyStore:
    """Thread-safe local API key store + incremental JSONL metadata usage counter."""

    def __init__(
        self,
        root: Path | str = DEFAULT_KEY_DIR,
        *,
        master_file: Path | str | None = None,
        keys_file: Path | str | None = None,
    ) -> None:
        self.root = Path(root)
        self.master_file = Path(master_file) if master_file is not None else (self.root / "proxy-api-key")
        self.keys_file = Path(keys_file) if keys_file is not None else (self.root / "proxy-keys.json")
        self.access_log = self.root / "proxy-access.jsonl"
        self._key_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._usage_cache: dict = {
            "path": None,
            "inode": None,
            "offset": 0,
            "tail": b"",
            "by_key": {},
            "days": {},
            "recent": [],
        }

    def ensure_master_key(self) -> str:
        """Create the master API key file (0600) atomically if missing/empty and return the key."""
        with self._key_lock:
            self.root.mkdir(parents=True, exist_ok=True)
            self.master_file.parent.mkdir(parents=True, exist_ok=True)
            if not self.master_file.is_file():
                try:
                    fd = os.open(
                        str(self.master_file),
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o600,
                    )
                except FileExistsError:
                    pass
                else:
                    with os.fdopen(fd, "w", encoding="utf-8") as stream:
                        stream.write(KEY_PREFIX + secrets.token_urlsafe(48) + "\n")
                    _chmod_600(self.master_file)
            key = self.master_file.read_text(encoding="utf-8").strip()
            if not key:
                key = KEY_PREFIX + secrets.token_urlsafe(48)
                _atomic_write_secret(self.master_file, key + "\n")
            else:
                _chmod_600(self.master_file)
            return key

    def master_key(self) -> str:
        if not self.master_file.is_file():
            return self.ensure_master_key()
        key = self.master_file.read_text(encoding="utf-8").strip()
        return key or self.ensure_master_key()

    def _read_keys(self) -> list[dict]:
        try:
            data = json.loads(self.keys_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return []
            items = data.get("keys", [])
            return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []
        except (OSError, ValueError):
            return []

    def _write_keys(self, entries: list[dict]) -> None:
        self.keys_file.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix="proxy-keys.", suffix=".tmp", dir=str(self.keys_file.parent))
        tmp_path = Path(name)
        try:
            _chmod_600(tmp_path)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"version": 1, "keys": entries}, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            tmp_path.replace(self.keys_file)
            _chmod_600(self.keys_file)
        finally:
            tmp_path.unlink(missing_ok=True)

    def entries(self) -> list[dict]:
        master = self.master_key()
        return [
            {
                "id": "master",
                "name": "系统主 Key",
                "key": master,
                "created_at": 0,
                "expires_at": 0,
                "max_requests": 0,
                "master": True,
            }
        ] + [{**item, "master": False} for item in self._read_keys()]

    def create(self, name: str, days: int | str = 0, max_requests: int | str = 0) -> dict:
        clean_name = " ".join(str(name or "").split())
        if not clean_name or len(clean_name) > 40:
            raise ValueError("名称长度应为 1–40 字")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in clean_name) or not _SAFE_KEY_NAME_RE.fullmatch(clean_name):
            raise ValueError("名称仅允许中英文、数字、空格及 -_.:()/ 字符")
        try:
            days_i = int(days)
            max_req_i = int(max_requests)
        except (TypeError, ValueError):
            raise ValueError("有效期或请求额度无效") from None
        if days_i not in VALID_DAYS:
            raise ValueError("有效期只支持永久、1、7、30、90 天")
        if not 0 <= max_req_i <= MAX_REQUESTS:
            raise ValueError("请求额度应在 0–1 亿之间，0 为不限")
        with self._key_lock:
            items = self._read_keys()
            if clean_name == "系统主 Key" or any(item.get("name") == clean_name for item in items):
                raise ValueError("已有同名 Key")
            now = int(time.time())
            item = {
                "id": "k" + secrets.token_hex(6),
                "name": clean_name,
                "key": KEY_PREFIX + secrets.token_urlsafe(48),
                "created_at": now,
                "expires_at": now + days_i * 86400 if days_i else 0,
                "max_requests": max_req_i,
            }
            self._write_keys(items + [item])
            return dict(item)

    def delete(self, key_id: str) -> None:
        if key_id == "master":
            raise ValueError("系统主 Key 不能删除")
        with self._key_lock:
            items = self._read_keys()
            remaining = [item for item in items if item.get("id") != key_id]
            if len(remaining) == len(items):
                raise ValueError("没有这个 Key")
            self._write_keys(remaining)

    def record(
        self,
        method: str,
        path: str,
        status_code: int,
        elapsed_s: float,
        bytes_out: int,
        key_id: str,
        model: str,
        tokens: tuple[int, int],
        extra: dict | None = None,
    ) -> None:
        item: dict = {
            "time": int(time.time()),
            "method": method,
            "path": path,
            "status": int(status_code),
            "elapsed_s": round(float(elapsed_s), 3),
            "bytes_out": int(bytes_out),
            "key_id": key_id or "legacy",
            "model": model or "",
            "input": int(tokens[0] or 0),
            "output": int(tokens[1] or 0),
        }
        if isinstance(extra, dict):
            item.update(extra)
        try:
            with self._log_lock:
                self.access_log.parent.mkdir(parents=True, exist_ok=True)
                with self.access_log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def usage(self) -> dict:
        with self._usage_lock:
            try:
                stat = self.access_log.stat()
            except OSError:
                stat = None
            path = str(self.access_log)
            inode = (stat.st_dev, stat.st_ino) if stat else None
            c = self._usage_cache
            if c["path"] != path or c["inode"] != inode or (stat and stat.st_size < c["offset"]):
                c.update(path=path, inode=inode, offset=0, tail=b"", by_key={}, days={}, recent=[])
            if stat and stat.st_size > c["offset"]:
                with self.access_log.open("rb") as stream:
                    stream.seek(c["offset"])
                    chunk = c["tail"] + stream.read(stat.st_size - c["offset"])
                lines = chunk.split(b"\n")
                c["tail"] = lines.pop()
                c["offset"] = stat.st_size
                for line in lines:
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(item, dict):
                        continue
                    kid = str(item.get("key_id") or "legacy")
                    stamp = int(item.get("time") or 0)
                    day = time.strftime("%Y-%m-%d", time.localtime(stamp))
                    by_key = c["by_key"].setdefault(
                        kid, {"requests": 0, "errors": 0, "input": 0, "output": 0, "last": 0}
                    )
                    by_day = c["days"].setdefault(
                        day, {"requests": 0, "errors": 0, "input": 0, "output": 0}
                    )
                    for target in (by_key, by_day):
                        target["requests"] += 1
                        target["errors"] += int(int(item.get("status") or 0) >= 400)
                        target["input"] += int(item.get("input") or 0)
                        target["output"] += int(item.get("output") or 0)
                    by_key["last"] = max(by_key["last"], stamp)
                    c["recent"].append(item)
                    if len(c["recent"]) > 100:
                        del c["recent"][:-100]
            return {
                "by_key": json.loads(json.dumps(c["by_key"])),
                "days": json.loads(json.dumps(c["days"])),
                "recent": list(c["recent"]),
            }

    def authenticate(self, value: str, *, now: float | None = None) -> tuple[dict | None, int]:
        if not value:
            return None, 401
        match = None
        for entry in self.entries():
            if hmac.compare_digest(value, entry["key"]):
                match = entry
        cur = time.time() if now is None else now
        if not match or (match.get("expires_at", 0) and cur >= match["expires_at"]):
            return None, 401
        limit = int(match.get("max_requests") or 0)
        if limit and self.usage()["by_key"].get(match["id"], {}).get("requests", 0) >= limit:
            return None, 402
        return match, 200

    def public_entries(self, *, include_secret: bool = False) -> list[dict]:
        stats = self.usage()["by_key"]
        result: list[dict] = []
        for entry in self.entries():
            key = entry["key"]
            used = stats.get(entry["id"], {})
            masked = (key[:9] + "…" + key[-4:]) if len(key) > 14 else (key[:3] + "…")
            row = {
                "id": entry["id"],
                "name": entry["name"],
                "masked_key": masked,
                "created_at": entry.get("created_at", 0),
                "expires_at": entry.get("expires_at", 0),
                "max_requests": entry.get("max_requests", 0),
                "master": bool(entry.get("master")),
                "usage": used,
            }
            if include_secret:
                row["key"] = key
            result.append(row)
        return result


class UsageCapture:
    """Zero-copy-friendly metadata parser for OpenAI / Responses / Anthropic JSON & SSE."""

    def __init__(self, content_type: str) -> None:
        self.sse = "text/event-stream" in (content_type or "").lower()
        self.buffer = b""
        self.tokens: tuple[int, int] = (0, 0)
        self.cached_tokens = 0
        self.response_id: str | None = None

    def _extract_usage(self, usage: dict) -> None:
        prev_in, prev_out = self.tokens
        prompt_tok = prev_in
        comp_tok = prev_out
        cached = self.cached_tokens
        try:
            cache_read = usage.get("cache_read_input_tokens")
            cache_create = usage.get("cache_creation_input_tokens")
            if usage.get("prompt_tokens") is not None:
                prompt_tok = int(usage.get("prompt_tokens") or 0)
            elif usage.get("input_tokens") is not None:
                base_in = int(usage.get("input_tokens") or 0)
                if cache_read is not None or cache_create is not None:
                    prompt_tok = base_in + int(cache_read or 0) + int(cache_create or 0)
                else:
                    prompt_tok = base_in
            if usage.get("completion_tokens") is not None:
                comp_tok = int(usage.get("completion_tokens") or 0)
            elif usage.get("output_tokens") is not None:
                comp_tok = int(usage.get("output_tokens") or 0)
            self.tokens = (prompt_tok, comp_tok)
        except (TypeError, ValueError):
            pass

        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            try:
                cached = int(details.get("cached_tokens") or 0)
            except (TypeError, ValueError):
                pass
        self.cached_tokens = cached

    def _inspect_obj(self, obj: object) -> None:
        if not isinstance(obj, dict):
            return
        if isinstance(obj.get("id"), str) and not self.response_id:
            self.response_id = obj["id"]
        if isinstance(obj.get("usage"), dict):
            self._extract_usage(obj["usage"])
        for nested in ("response", "message"):
            sub = obj.get(nested)
            if isinstance(sub, dict):
                self._inspect_obj(sub)

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        if self.sse:
            self.buffer += chunk
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                s = line.strip()
                if not s.startswith(b"data:"):
                    continue
                payload = s[5:].strip()
                if not payload or payload == b"[DONE]":
                    continue
                try:
                    self._inspect_obj(json.loads(payload))
                except ValueError:
                    pass
        else:
            if len(self.buffer) < 4 * 1024 * 1024:
                self.buffer += chunk

    def finish(self) -> None:
        if not self.sse and self.buffer:
            try:
                self._inspect_obj(json.loads(self.buffer))
            except ValueError:
                pass
