"""/diff and /files: mobile git diff viewer, patch download and workspace file sender.

Security guarantees:
- git status/diff are scoped strictly to the topic cwd (`--relative -- .`), never exposing sibling directories.
- git status uses `--porcelain=v1 -z` (NUL-delimited) so filenames with spaces/quotes/leading chars parse intact.
- inline buttons carry opaque expiring tokens bound to (chat_id, thread_id, cwd, rel_path), never mutable indices.
- file reads open directory components with O_NOFOLLOW + fstat regular-file check to eliminate TOCTOU symlink escape.
- uploads are submitted to the out-worker so callback dispatch never blocks the Telegram poll thread.
"""

import os
import secrets
import stat
import subprocess
import threading

from tg_bridge.bot.callbacks.router import CallbackRouter, Tap
from tg_bridge.bot.commands.base import ButtonRows, Command, CommandContext, CommandRegistry, Submitter
from tg_bridge.clock import Clock, SystemClock
from tg_bridge.store.artifacts import ArtifactRepo
from tg_bridge.store.sessions import SessionRepo
from tg_bridge.telegram.keyboards import CallbackData
from tg_bridge.telegram.messenger import Messenger
from tg_bridge.telegram.upload import UPLOAD_LIMIT_BYTES, DocumentSender, UploadRefused, mime_for

DIFF_HELP = "show git status and diff stat for this topic's folder, with patch download"
FILES_HELP = "list changed or folder files with one-tap download: /files [subpath]"
DIFF_PREFIX = "df"
FILES_PREFIX = "fl"
GIT_TIMEOUT = 5.0
MAX_FILE_BUTTONS = 8
MAX_PATCH_PREVIEW = 3200
TOKEN_TTL_SECONDS = 900.0
MAX_TOKENS = 256
NO_SESSION_MSG = "no session in this topic"
NO_CWD_MSG = "no working folder set for this topic"


def _git_bytes(cwd: str, *args: str) -> tuple[int, bytes, bytes]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=False,
            capture_output=True,
            timeout=GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode, proc.stdout or b"", proc.stderr or b""
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, b"", str(exc).encode("utf-8", "replace")


def _git_bytes_pinned(cwd: str, dev_ino: tuple[int, int] | None, *args: str) -> tuple[int, bytes, bytes]:
    """Runs git inside a directory fd pinned with O_NOFOLLOW + (st_dev, st_ino) to prevent root replacement TOCTOU."""
    if dev_ino is None:
        return 1, b"", b"working folder identity unavailable"
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_directory = getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(cwd, os.O_RDONLY | o_directory | o_nofollow)
    except OSError as exc:
        return 1, b"", f"folder unavailable: {exc.strerror or exc}".encode("utf-8", "replace")
    try:
        st = os.fstat(dir_fd)
        if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != dev_ino:
            return 1, b"", b"working folder changed"
        proc = subprocess.run(
            ["git", *args],
            check=False,
            capture_output=True,
            timeout=GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
            pass_fds=(dir_fd,),
            preexec_fn=lambda: os.fchdir(dir_fd),
        )
        return proc.returncode, proc.stdout or b"", proc.stderr or b""
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, b"", str(exc).encode("utf-8", "replace")
    finally:
        os.close(dir_fd)


def parse_porcelain_z(raw: bytes) -> list[tuple[str, str]]:
    """Parses `git status --porcelain=v1 -z` output into (xy_code, path) pairs without mangling filenames."""
    out: list[tuple[str, str]] = []
    parts = raw.split(b"\x00")
    i = 0
    while i < len(parts):
        entry = parts[i]
        i += 1
        if len(entry) < 4:
            continue
        xy = entry[:2].decode("utf-8", "replace")
        path = entry[3:].decode("utf-8", "replace")
        if ("R" in xy or "C" in xy) and i < len(parts):
            i += 1  # skip original path that follows in -z format
        if path:
            out.append((xy, path))
    return out


def _cwd_git_prefix(cwd: str) -> str:
    rc, out, _ = _git_bytes(cwd, "rev-parse", "--show-prefix")
    if rc != 0:
        return ""
    return out.decode("utf-8", "replace").strip()


def _changed_files_in_cwd(cwd: str) -> list[tuple[str, str]]:
    """Changed files strictly inside `cwd`, returned as (xy_code, cwd_relative_path)."""
    rc, out, _ = _git_bytes(cwd, "status", "--porcelain=v1", "-z", "--", ".")
    if rc != 0:
        return []
    prefix = _cwd_git_prefix(cwd)
    results: list[tuple[str, str]] = []
    seen: set[str] = set()
    for xy, repo_path in parse_porcelain_z(out):
        if prefix:
            if not repo_path.startswith(prefix):
                continue
            rel = repo_path[len(prefix):]
        else:
            rel = repo_path
        if rel and not rel.startswith("..") and rel not in seen:
            seen.add(rel)
            results.append((xy, rel))
    return results


def _dir_identity(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(os.path.realpath(path))
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    return (st.st_dev, st.st_ino)


def _read_confined_file(cwd: str, rel_path: str, expected_dev_ino: tuple[int, int] | None = None) -> bytes:
    """Opens `rel_path` strictly inside `cwd` without following symlinks (O_NOFOLLOW + root dev/ino verification)."""
    norm = os.path.normpath(rel_path)
    if os.path.isabs(norm) or norm in (".", "..") or norm.startswith(".." + os.sep):
        raise UploadRefused("path escapes working folder")
    parts = [p for p in norm.split(os.sep) if p and p != "."]
    if not parts:
        raise UploadRefused("empty path")
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_directory = getattr(os, "O_DIRECTORY", 0)
    try:
        root_target = cwd if expected_dev_ino is not None else os.path.realpath(cwd)
        dir_fd = os.open(root_target, os.O_RDONLY | o_directory | o_nofollow)
    except OSError as exc:
        raise UploadRefused(f"working folder unavailable: {exc.strerror or exc}") from None
    try:
        root_st = os.fstat(dir_fd)
        if not stat.S_ISDIR(root_st.st_mode):
            raise UploadRefused("working folder is not a directory")
        if expected_dev_ino is not None and (root_st.st_dev, root_st.st_ino) != expected_dev_ino:
            raise UploadRefused("working folder changed")
        for comp in parts[:-1]:
            next_fd = os.open(comp, os.O_RDONLY | o_directory | o_nofollow, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        file_fd = os.open(parts[-1], os.O_RDONLY | o_nofollow, dir_fd=dir_fd)
        try:
            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode):
                raise UploadRefused("not a regular file")
            if st.st_size > UPLOAD_LIMIT_BYTES:
                raise UploadRefused("file exceeds the Bot API 50 MB upload limit")
            with os.fdopen(file_fd, "rb") as handle:
                file_fd = -1
                return handle.read()
        finally:
            if file_fd >= 0:
                os.close(file_fd)
    except OSError as exc:
        raise UploadRefused(f"file unavailable: {exc.strerror or exc}") from None
    finally:
        os.close(dir_fd)


class DiffFilesCommands:
    """Provides /diff and /files with expiring opaque callback tokens and non-blocking worker uploads."""

    def __init__(
        self,
        *,
        sessions: SessionRepo,
        uploader: DocumentSender,
        messenger: Messenger | None = None,
        out: Submitter | None = None,
        artifacts: ArtifactRepo | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._sessions = sessions
        self._uploader = uploader
        self._messenger = messenger
        self._out = out
        self._artifacts = artifacts
        self._clock = clock if clock is not None else SystemClock()
        self._lock = threading.Lock()
        self._tokens: dict[str, tuple[int | str, int, str, str, tuple[int, int] | None, float]] = {}

    def register(self, registry: CommandRegistry) -> None:
        registry.register(Command("diff", DIFF_HELP, self._diff))
        registry.register(Command("files", FILES_HELP, self._files))

    def register_taps(self, router: CallbackRouter) -> None:
        router.on(DIFF_PREFIX, self._diff_tap)
        router.on(FILES_PREFIX, self._files_tap)

    def _issue_token(self, chat_id: int | str, thread_id: int, cwd: str, rel_path: str) -> str:
        now = self._clock.monotonic()
        token = secrets.token_hex(6)
        real_cwd = os.path.realpath(cwd)
        dev_ino = _dir_identity(real_cwd)
        with self._lock:
            expired = [k for k, v in self._tokens.items() if v[5] <= now]
            for k in expired:
                del self._tokens[k]
            while len(self._tokens) >= MAX_TOKENS:
                oldest = next(iter(self._tokens))
                del self._tokens[oldest]
            self._tokens[token] = (chat_id, thread_id, real_cwd, rel_path, dev_ino, now + TOKEN_TTL_SECONDS)
        return token

    def _resolve_token(self, token: str, chat_id: int | str, thread_id: int) -> tuple[str, str, tuple[int, int]] | None:
        now = self._clock.monotonic()
        with self._lock:
            entry = self._tokens.get(token)
        if entry is None:
            return None
        e_chat, e_thread, real_cwd, rel, dev_ino, exp = entry
        if dev_ino is None or exp <= now or str(e_chat) != str(chat_id) or e_thread != thread_id:
            return None
        return real_cwd, rel, dev_ino

    def _submit(self, fn, *args) -> None:
        if self._out is not None:
            self._out.submit(fn, *args)
        else:
            fn(*args)

    def _diff(self, ctx: CommandContext, args: str) -> None:
        row = self._sessions.get(ctx.thread_id)
        if row is None:
            ctx.say(NO_SESSION_MSG)
            return
        if not row.cwd or not os.path.isdir(row.cwd):
            ctx.say(NO_CWD_MSG)
            return
        rc, _, _ = _git_bytes(row.cwd, "rev-parse", "--is-inside-work-tree")
        if rc != 0:
            ctx.say(f"📄 Not a git repository: {row.cwd}")
            return
        entries = _changed_files_in_cwd(row.cwd)
        if not entries:
            ctx.say("✨ Working tree is clean (no uncommitted changes in this folder).")
            return
        _, stat_raw, _ = _git_bytes(row.cwd, "diff", "--relative", "--stat", "--", ".")
        status_lines = "\n".join(f"{xy} {rel}" for xy, rel in entries[:40])
        stat_text = stat_raw.decode("utf-8", "replace").strip()
        lines = ["📄 Working Tree Changes", "", status_lines[:1800]]
        if stat_text:
            lines += ["", stat_text[:1400]]
        patch_tok = self._issue_token(ctx.chat_id, ctx.thread_id, row.cwd, "__patch__")
        rows: ButtonRows = [[("📥 Download .patch", CallbackData(DIFF_PREFIX, (ctx.thread_id, patch_tok)))]]
        for _, rel in entries[:MAX_FILE_BUTTONS]:
            tok = self._issue_token(ctx.chat_id, ctx.thread_id, row.cwd, rel)
            label = rel if len(rel) <= 36 else "…" + rel[-35:]
            rows.append([(f"🔍 {label}", CallbackData(DIFF_PREFIX, (ctx.thread_id, tok)))])
        ctx.say_buttons("\n".join(lines), rows)

    def _diff_tap(self, tap: Tap) -> None:
        if len(tap.args) != 2 or not tap.args[0].isdigit() or tap.chat_id is None:
            return
        thread, token = int(tap.args[0]), tap.args[1]
        resolved = self._resolve_token(token, tap.chat_id, thread)
        if resolved is None:
            tap.toast("Expired — run /diff again")
            return
        cwd, target, dev_ino = resolved
        row = self._sessions.get(thread)
        if row is None or os.path.realpath(row.cwd) != cwd or _dir_identity(row.cwd) != dev_ino:
            tap.toast("Folder changed — run /diff again")
            return
        if target == "__patch__":
            tap.toast("📥 Preparing patch…")
            self._submit(self._send_patch_job, tap.chat_id, thread, cwd, dev_ino, row.name or str(thread))
            return
        tap.toast(f"📄 {os.path.basename(target)}")
        self._submit(self._send_file_diff_job, tap.chat_id, thread, cwd, dev_ino, target)

    def _send_patch_job(self, chat_id: int | str, thread: int, cwd: str,
                        dev_ino: tuple[int, int] | None, topic: str) -> None:
        rc, patch, _ = _git_bytes_pinned(cwd, dev_ino, "diff", "--relative", "--", ".")
        if rc != 0 or not patch:
            if self._messenger is not None:
                self._messenger.send_text(chat_id, thread, "No unstaged diff in this folder.")
            return
        try:
            self._uploader.send_doc_bytes(
                chat_id, thread, patch, "changes.patch", "text/x-diff", caption=f"Patch for {topic}"
            )
        except Exception as exc:
            if self._messenger is not None:
                self._messenger.send_text(chat_id, thread, f"Patch upload failed: {str(exc)[:120]}")

    def _send_file_diff_job(self, chat_id: int | str, thread: int, cwd: str,
                            dev_ino: tuple[int, int] | None, rel: str) -> None:
        rc, raw, _ = _git_bytes_pinned(cwd, dev_ino, "diff", "--relative", "--", f":(literal){rel}")
        text = raw.decode("utf-8", "replace") if rc == 0 and raw else "(untracked or binary file — use /files to download)"
        preview = text[:MAX_PATCH_PREVIEW] + ("\n…(truncated)" if len(text) > MAX_PATCH_PREVIEW else "")
        if self._messenger is not None:
            self._messenger.send_text(chat_id, thread, f"📄 {rel}\n\n{preview}")

    def _files(self, ctx: CommandContext, args: str) -> None:
        row = self._sessions.get(ctx.thread_id)
        if row is None:
            ctx.say(NO_SESSION_MSG)
            return
        if not row.cwd or not os.path.isdir(row.cwd):
            ctx.say(NO_CWD_MSG)
            return
        candidates = self._list_candidates(row.thread_id, row.cwd, args.strip())
        if not candidates:
            ctx.say("📎 No files found.")
            return
        rows: ButtonRows = []
        lines = [f"📎 Files in {args.strip() or os.path.basename(row.cwd)}:"]
        for idx, rel in enumerate(candidates[:MAX_FILE_BUTTONS]):
            tok = self._issue_token(ctx.chat_id, ctx.thread_id, row.cwd, rel)
            lines.append(f"{idx + 1}. {rel}")
            label = rel if len(rel) <= 36 else "…" + rel[-35:]
            rows.append([(f"⬇️ {label}", CallbackData(FILES_PREFIX, (ctx.thread_id, tok)))])
        ctx.say_buttons("\n".join(lines), rows)

    def _files_tap(self, tap: Tap) -> None:
        if len(tap.args) != 2 or not tap.args[0].isdigit() or tap.chat_id is None:
            return
        thread, token = int(tap.args[0]), tap.args[1]
        resolved = self._resolve_token(token, tap.chat_id, thread)
        if resolved is None:
            tap.toast("Expired — run /files again")
            return
        cwd, rel, dev_ino = resolved
        row = self._sessions.get(thread)
        if row is None or os.path.realpath(row.cwd) != cwd or _dir_identity(row.cwd) != dev_ino:
            tap.toast("Folder changed — run /files again")
            return
        tap.toast(f"📎 Sending {os.path.basename(rel)}…")
        self._submit(self._send_file_job, tap.chat_id, thread, cwd, rel, dev_ino)

    def _send_file_job(self, chat_id: int | str, thread: int, cwd: str, rel: str,
                       dev_ino: tuple[int, int]) -> None:
        try:
            data = _read_confined_file(cwd, rel, expected_dev_ino=dev_ino)
            name = os.path.basename(rel)
            self._uploader.send_doc_bytes(chat_id, thread, data, name, mime_for(name), caption=rel)
        except Exception as exc:
            if self._messenger is not None:
                self._messenger.send_text(chat_id, thread, f"File send failed: {str(exc)[:120]}")

    def _list_candidates(self, thread_id: int, cwd: str, subpath: str) -> list[str]:
        root = os.path.realpath(cwd)
        if subpath:
            norm = os.path.normpath(subpath)
            if os.path.isabs(norm) or norm.startswith(".."):
                return []
            target = os.path.realpath(os.path.join(root, norm))
            if target != root and not target.startswith(root + os.sep):
                return []
            if os.path.isfile(target) and not os.path.islink(os.path.join(root, norm)):
                return [os.path.relpath(target, root)]
            if os.path.isdir(target):
                out: list[str] = []
                for name in sorted(os.listdir(target)):
                    if name.startswith("."):
                        continue
                    cand = os.path.join(target, name)
                    if not os.path.islink(cand) and os.path.isfile(cand):
                        out.append(os.path.relpath(cand, root))
                return out
            return []
        found: list[str] = []
        if self._artifacts is not None:
            last = self._artifacts.last_exchange(thread_id)
            if last is not None:
                for p in last.payload.get("files") or []:
                    cand = os.path.join(root, str(p))
                    real = os.path.realpath(cand)
                    if (real == root or real.startswith(root + os.sep)) and os.path.isfile(real):
                        rel = os.path.relpath(real, root)
                        if rel not in found:
                            found.append(rel)
        for _, rel in _changed_files_in_cwd(cwd):
            full = os.path.join(root, rel)
            if not os.path.islink(full) and os.path.isfile(full) and rel not in found:
                found.append(rel)
        return found
