"""ObservationPack: archive large tool results; project placeholders at request time.

Port of NVlabs/SoL-Pi observation-pack. The stored conversation is never truncated.
Projection happens on a copy of the provider request messages (Hermes
``llm_request`` middleware), not via ``transform_tool_result``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .action_fusion import THEN_RUN_FAILED

try:
    import fcntl
except ImportError:  # non-POSIX hosts: omit optional ledger telemetry
    fcntl = None

THRESHOLD_BYTES = 10 * 1024
FULL_SENDS = 2
LIVE_THRESHOLD_BYTES = 16 * 1024
BATCH_MAX_WAIT = 4
PLACEHOLDER_EXCERPT_BYTES = 1024
RECALL_MAX_BYTES = 16 * 1024
RECALL_MAX_LINES = 400
RECALL_HEADER_RESERVE_BYTES = 512
RECALL_HEADER_LINES = 2
OBSERVATION_ID_PATTERN = re.compile(r"^obs_[a-f0-9]{24}$")
EVIDENCE_REDUCER_RECEIPT_PREFIX = "sol_pi_evidence_receipt_v1"
CHARS_PER_TOKEN = 4


def hash_text(value: str | bytes) -> str:
    data = value if isinstance(value, bytes) else value.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def estimate_tokens(text: str) -> int:
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def count_lines(text: str) -> int:
    if not text:
        return 0
    lines = 0 if text.endswith("\n") else 1
    return lines + text.count("\n")


def is_observation_id(obs_id: str) -> bool:
    return bool(OBSERVATION_ID_PATTERN.fullmatch(obs_id))


def utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def observation_path(runtime_root: Path, obs_id: str) -> Path:
    return runtime_root / "observation-pack" / "objects" / f"{obs_id}.txt"


def ledger_path(runtime_root: Path) -> Path:
    return runtime_root / "observation-pack" / "ledger.jsonl"


def runtime_root_for_session(session_id: str, hermes_home: Path | None = None) -> Path:
    from .config import _hermes_home

    home = hermes_home or _hermes_home()
    # Display-only slugs collide ("tenant/a" and "tenant:a" both become
    # "tenant_a"). Sharing a directory would also share archived observations,
    # recall access, and the ledger across distinct sessions.
    slug = "".join(
        ch if ch.isascii() and (ch.isalnum() or ch in "-_") else "_"
        for ch in session_id[:40]
    ) or "default"
    digest = hashlib.sha256(session_id.encode("utf-8", "surrogatepass")).hexdigest()
    return home / "sol-pi" / f"{slug}-{digest}"


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "\n".join(parts)
    return ""


def is_pure_text_tool_result(message: Mapping[str, Any]) -> bool:
    role = message.get("role")
    if role not in {"tool", "toolResult"}:
        return False
    if message.get("isError") or message.get("is_error"):
        return False
    content = message.get("content")
    if content is None:
        return False
    if isinstance(content, str):
        return True
    # Archives retain text only. Metadata-bearing or malformed blocks cannot
    # be reconstructed by recall, so preserve their entire tool result.
    if isinstance(content, list) and content and all(
        (
            isinstance(b, str)
            or (
                isinstance(b, Mapping)
                and set(b) == {"type", "text"}
                and b.get("type") == "text"
                and isinstance(b.get("text"), str)
            )
        )
        for b in content
    ):
        return True
    return False


def tool_name_of(message: Mapping[str, Any]) -> str:
    return str(message.get("name") or message.get("toolName") or message.get("tool_name") or "tool")


def tool_call_id_of(message: Mapping[str, Any]) -> str:
    return str(
        message.get("tool_call_id")
        or message.get("toolCallId")
        or message.get("id")
        or ""
    )


@dataclass(frozen=True)
class Observation:
    id: str
    content_hash: str
    file_path: Path
    tool_name: str
    text: str
    bytes: int
    lines: int
    tokens: int


def contains_reducer_receipt(text: str) -> bool:
    return any(line == EVIDENCE_REDUCER_RECEIPT_PREFIX for line in text.split("\n"))


def create_observation(message: Mapping[str, Any], runtime_root: Path) -> Observation | None:
    text = _message_text(message)
    if contains_reducer_receipt(text):
        return None
    size = utf8_len(text)
    if size <= THRESHOLD_BYTES:
        return None
    # Hermes tool errors are JSON envelopes in content, not necessarily
    # message-level isError flags. Keep explicit failures visible in full.
    try:
        payload = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        payload = None
    if isinstance(payload, dict) and (
        payload.get("error")
        or payload.get("success") is False
        or payload.get("then_run") == THEN_RUN_FAILED
        or (type(payload.get("exit_code")) is int and payload["exit_code"] != 0)
    ):
        return None
    if not str(runtime_root):
        raise ValueError("Persistent SoL-Pi runtime directory is unavailable")
    content_hash = hash_text(text)
    tool_name = tool_name_of(message)
    tool_call_id = tool_call_id_of(message)
    key = f"{tool_name}\0{tool_call_id}\0{content_hash}"  # nested f-string with \0 needs Python 3.12+
    obs_id = f"obs_{hash_text(key)[:24]}"
    return Observation(
        id=obs_id,
        content_hash=content_hash,
        file_path=observation_path(runtime_root, obs_id),
        tool_name=tool_name,
        text=text,
        bytes=size,
        lines=count_lines(text),
        tokens=estimate_tokens(text),
    )


def _validate_stored(observation: Observation) -> None:
    before = observation.file_path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise OSError(f"Content-addressed observation is not a regular file for {observation.id}")
    # Refuse platforms without nonblocking open rather than risk hanging on a
    # FIFO substituted between lstat and open. NOFOLLOW is additional defense;
    # descriptor identity checks still reject symlink targets without that flag.
    if not hasattr(os, "O_NONBLOCK"):
        raise OSError("Safe nonblocking archive validation is unavailable")
    fd = os.open(observation.file_path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise OSError(f"Content-addressed observation changed during validation for {observation.id}")
        if opened.st_size != observation.bytes:
            raise OSError(f"Content-addressed observation size mismatch for {observation.id}")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            # Bound reads even if a concurrent writer grows the same inode.
            existing = stream.read(observation.bytes + 1)
    finally:
        os.close(fd)
    if len(existing) != observation.bytes:
        raise OSError(f"Content-addressed observation size mismatch for {observation.id}")
    if hash_text(existing) != observation.content_hash:
        raise OSError(f"Content-addressed observation hash mismatch for {observation.id}")


def ensure_stored(observation: Observation) -> None:
    directory = observation.file_path.parent
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    if directory.is_symlink() or not directory.is_dir():
        raise OSError(f"Observation directory is not a regular directory for {observation.id}")
    # A previously published object needs verification, not another write.
    # Keep the same validator for a concurrent publisher's EEXIST result.
    if observation.file_path.exists():
        _validate_stored(observation)
        return
    # Publish only complete objects. A short write or interrupted writer must
    # never expose a truncated archive to projection or a concurrent reader.
    fd, temporary_name = tempfile.mkstemp(prefix=".observation-", dir=directory)
    temporary = Path(temporary_name)
    try:
        try:
            remaining = memoryview(observation.text.encode("utf-8"))
            while remaining:
                written = os.write(fd, remaining)
                if written <= 0:
                    raise OSError("Observation write made no progress")
                remaining = remaining[written:]
        finally:
            os.close(fd)
        try:
            # Same-directory hard linking is atomic and never replaces an
            # existing object (including one published by a concurrent writer).
            os.link(temporary, observation.file_path)
        except FileExistsError:
            _validate_stored(observation)
    finally:
        temporary.unlink(missing_ok=True)


def _complete_line_excerpt(text: str, budget_bytes: int, from_end: bool) -> str:
    lines = re.split(r"(?<=\n)", text)
    if lines and lines[-1] == "":
        lines = lines[:-1]
    selected: list[str] = []
    selected_bytes = 0
    index = len(lines) - 1 if from_end else 0
    while 0 <= index < len(lines):
        line = lines[index]
        line_bytes = utf8_len(line)
        if selected_bytes + line_bytes > budget_bytes:
            break
        if from_end:
            selected.insert(0, line)
        else:
            selected.append(line)
        selected_bytes += line_bytes
        index += -1 if from_end else 1
    return "".join(selected)


def placeholder_for(observation: Observation) -> str:
    head_budget = PLACEHOLDER_EXCERPT_BYTES // 2
    tail_budget = PLACEHOLDER_EXCERPT_BYTES - head_budget
    head = _complete_line_excerpt(observation.text, head_budget, False)
    tail = _complete_line_excerpt(observation.text, tail_budget, True)
    return "\n".join(
        [
            f"[large tool result replaced after its first {FULL_SENDS} provider requests]",
            f"id: {observation.id}",
            f"tool: {observation.tool_name}",
            f"original_bytes: {observation.bytes}",
            f"original_lines: {observation.lines}",
            f"estimated_tokens: {observation.tokens}",
            f'retrieve: call obs_recall with {{"id":"{observation.id}","offset":0}}; continue with returned next_offset',
            f"[first complete lines, up to {head_budget} bytes]",
            head,
            f"[middle omitted; last complete lines, up to {tail_budget} bytes]",
            tail,
            f"[{observation.bytes} original bytes omitted]",
        ]
    )


def append_ledger(runtime_root: Path, entry: Mapping[str, Any]) -> None:
    path = ledger_path(runtime_root)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **dict(entry)}
    record = (json.dumps(payload) + "\n").encode("utf-8")
    if not hasattr(os, "O_NONBLOCK"):
        # Optional telemetry must not risk a blocking special-file open.
        return
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    if path.is_symlink():
        raise OSError("Observation ledger must not be a symlink")
    fd = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("Observation ledger must be a regular file")
        if not _try_lock(fd):
            # Telemetry is optional; unlocked short writes can corrupt other records.
            return
        # A writer that died mid-record leaves no trailing newline; never glue onto it.
        size = os.fstat(fd).st_size
        if size and os.lseek(fd, size - 1, os.SEEK_SET) >= 0 and os.read(fd, 1) != b"\n":
            record = b"\n" + record
        view = memoryview(record)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("Observation ledger write made no progress")
            view = view[written:]
    finally:
        os.close(fd)


def _try_lock(fd: int) -> bool:
    """Bound lock retries to ~100ms; skip optional telemetry if unavailable."""
    if fcntl is None:
        return False
    for _ in range(50):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            time.sleep(0.002)
        except OSError:  # e.g. ENOLCK on NFS: do not risk corrupting the ledger
            return False
    return False


def _clone_message(message: Mapping[str, Any]) -> dict[str, Any]:
    cloned = dict(message)
    content = message.get("content")
    if isinstance(content, list):
        cloned["content"] = [dict(b) if isinstance(b, Mapping) else b for b in content]
    return cloned


def _set_text(message: dict[str, Any], text: str) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        message["content"] = [{"type": "text", "text": text}]
    else:
        message["content"] = text
    return message


def _prior_assistant_counts(messages: list[Mapping[str, Any]]) -> list[int]:
    counts = [0] * len(messages)
    assistant_count = 0
    for index in range(len(messages) - 1, -1, -1):
        counts[index] = assistant_count
        if messages[index].get("role") == "assistant":
            assistant_count += 1
    return counts


@dataclass
class Batch:
    # One route in one session, guarded by the plugin's lock.
    requests: dict[str, int] = field(default_factory=dict)
    full_sends: dict[str, int] = field(default_factory=dict)
    cutovers: dict[str, int] = field(default_factory=dict)
    waiting_since: int | None = None
    cache_reported: bool = False


def project_messages(
    messages: Iterable[Mapping[str, Any]],
    runtime_root: Path,
    sent_counts: dict[str, int] | None = None,
    *,
    batch: Batch | None = None,
    request_id: str = "",
) -> list[dict[str, Any]]:
    """Request-time projection. Does not mutate the caller's list or stored history."""
    source = [_clone_message(m) for m in messages]
    counts = sent_counts if sent_counts is not None else {}
    prior = _prior_assistant_counts(source)
    request_index = (prior[0] + 1) if prior else 1
    projected = list(source)
    # Duplicate appearances share one provider request, not separate sends.
    # Retain the initial count even after earlier occurrences update counts.
    request_previous_sends: dict[str, int] = {}

    eligible = []
    for index, message in enumerate(source):
        if not is_pure_text_tool_result(message):
            continue
        try:
            observation = create_observation(message, runtime_root)
            if observation is None or (batch is not None and observation.bytes < LIVE_THRESHOLD_BYTES):
                continue
            if batch is not None and batch.cache_reported and observation.id not in batch.cutovers:
                continue
            ensure_stored(observation)
            eligible.append((index, observation))
        except Exception:
            continue

    if batch is not None:
        new_request = request_id not in batch.requests
        request_index = batch.requests.setdefault(request_id, len(batch.requests) + 1)
        if new_request and not batch.cache_reported:
            staged = {obs.id for _, obs in eligible} - batch.cutovers.keys()
            ready = {key for key in staged if batch.full_sends.get(key, 0) >= FULL_SENDS}
            if ready:
                if batch.waiting_since is None:
                    batch.waiting_since = request_index
                if ready == staged or request_index - batch.waiting_since >= BATCH_MAX_WAIT:
                    batch.cutovers.update(dict.fromkeys(ready, request_index))
                    batch.waiting_since = None
            else:
                batch.waiting_since = None
            for key in staged - batch.cutovers.keys():
                batch.full_sends[key] = min(FULL_SENDS, batch.full_sends.get(key, 0) + 1)

    for index, observation in eligible:
        message = source[index]
        try:
            send_key = f"{runtime_root}\0{observation.id}"
            previous_sends = request_previous_sends.setdefault(
                send_key, counts.get(send_key, prior[index])
            )
            packed = (previous_sends >= FULL_SENDS if batch is None
                      else batch.cutovers.get(observation.id, request_index + 1) <= request_index)
            if not packed:
                append_ledger(
                    runtime_root,
                    {
                        "event": "full",
                        "id": observation.id,
                        "request": request_index,
                        "tool": observation.tool_name,
                        "originalBytes": observation.bytes,
                    },
                )
                counts[send_key] = previous_sends + 1
                continue
            placeholder = placeholder_for(observation)
            append_ledger(
                runtime_root,
                {
                    "event": "placeholder",
                    "id": observation.id,
                    "request": request_index,
                    "sendNumber": previous_sends + 1,
                    "tool": observation.tool_name,
                    "originalBytes": observation.bytes,
                    "placeholderTokens": estimate_tokens(placeholder),
                },
            )
            projected[index] = _set_text(_clone_message(message), placeholder)
            counts[send_key] = previous_sends + 1
        except Exception:
            # Fail open: packing must never cost the agent its observation.
            continue
    return projected


def read_recall_chunk(
    path: Path,
    offset: int,
    *,
    max_bytes: int,
    max_lines: int,
) -> dict[str, Any]:
    expected = path.lstat()
    if not stat.S_ISREG(expected.st_mode):
        raise FileNotFoundError(path)
    # Keep validation and reading on one descriptor. NONBLOCK prevents an
    # attacker-swapped FIFO from hanging before its type can be checked.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
            raise OSError("Observation changed while opening")
        size = opened.st_size
        if offset > size:
            raise ValueError(f"Offset {offset} exceeds observation size {size}")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            handle.seek(offset)
            buffer = handle.read(max_bytes + 4)
    finally:
        os.close(fd)
    end = min(len(buffer), max_bytes)
    newline_count = 0
    for index in range(end):
        if buffer[index] != 0x0A:
            continue
        newline_count += 1
        if newline_count == max_lines:
            end = index + 1
            break
    while end > 0 and end < len(buffer) and (buffer[end] & 0xC0) == 0x80:
        end -= 1
    chunk = buffer[:end]
    next_offset = offset + len(chunk)
    if next_offset == offset and next_offset < size:
        # A truncated archive or unusably small UTF-8 budget must not return
        # an apparently successful page that tells callers to repeat forever.
        raise ValueError("Observation recall made no progress before EOF; archive or read budget may have changed")
    text = chunk.decode("utf-8")
    return {
        "text": text,
        "bytes": len(chunk),
        "lines": count_lines(text) if text else 0,
        "nextOffset": next_offset,
        "eof": next_offset >= size,
    }


def recall(runtime_root: Path, obs_id: str, offset: int = 0) -> str:
    if not isinstance(obs_id, str) or not is_observation_id(obs_id):
        # Never reflect arbitrary caller content into an unbounded tool result.
        return json.dumps({"error": "Invalid observation id: expected obs_ followed by 24 lowercase hexadecimal characters"})
    path = observation_path(runtime_root, obs_id)
    limits = {
        "max_bytes": RECALL_MAX_BYTES - RECALL_HEADER_RESERVE_BYTES,
        "max_lines": RECALL_MAX_LINES - RECALL_HEADER_LINES,
    }
    # Budget the actual returned JSON, including escaping and envelope fields,
    # not just its decoded content. Shrinking preserves UTF-8 boundaries and
    # uses the final chunk's byte offset so subsequent pages remain lossless.
    while True:
        try:
            chunk = read_recall_chunk(path, offset, **limits)
        except FileNotFoundError:
            return json.dumps({"error": f"Unknown observation id: {obs_id}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})
        header = (
            f"[obs_recall id={obs_id} offset={offset} next_offset={chunk['nextOffset']} eof={chunk['eof']}]\n"
            f"[chunk_bytes={chunk['bytes']} chunk_lines={chunk['lines']}; use next_offset to continue]"
        )
        content = f"{header}\n{chunk['text']}"
        response = json.dumps({
            "id": obs_id, "offset": offset, "next_offset": chunk["nextOffset"],
            "eof": chunk["eof"], "bytes": chunk["bytes"], "lines": chunk["lines"],
            "content": content,
        })
        if utf8_len(response) <= RECALL_MAX_BYTES and count_lines(content) <= RECALL_MAX_LINES:
            break
        if limits["max_bytes"] <= 4:
            return json.dumps({"error": "Recall output exceeded its hard limit"})
        limits["max_bytes"] = max(4, limits["max_bytes"] // 2)
    try:  # The ledger is accounting only; never fail a successful recall on it.
        append_ledger(
            runtime_root,
            {
                "event": "recall",
                "id": obs_id,
                "offset": offset,
                "bytes": chunk["bytes"],
                "lines": chunk["lines"],
                "nextOffset": chunk["nextOffset"],
                "eof": chunk["eof"],
            },
        )
    except OSError:
        pass
    return response


def project_request(
    request: Mapping[str, Any], runtime_root: Path, sent_counts: dict[str, int] | None = None,
    *, batch: Batch | None = None, request_id: str = "",
) -> dict[str, Any] | None:
    """``llm_request`` middleware body: project ``messages`` in the outgoing provider kwargs.

    Returns ``{"request": ...}`` only when the projection changed something, so Hermes sends
    the request untouched otherwise. Stored history is never mutated.
    """
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    projected = project_messages(messages, runtime_root, sent_counts, batch=batch, request_id=request_id)
    if projected == messages:
        return None
    return {"request": {**request, "messages": projected}, "source": "sol-pi", "reason": "observation-pack"}
