"""Text to a Telegram voice note: Microsoft's online voices (the edge-tts CLI), then ffmpeg to OGG/Opus.

Speech.synth(text) returns the OGG bytes, or None when every attempt failed. The online service is unofficial and
sometimes drops a request, so a failed attempt is retried ATTEMPTS times with a growing pause. Both tools run as child
processes (the bridge itself has no third-party package): edge-tts reads the text from a file, so a text that starts
with a dash or is very long is still taken as text, and writes an MP3 that ffmpeg turns into the mono Opus file
Telegram plays as a voice note. Each attempt works in its own temporary folder, removed at its end.
"""

import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence

from tg_bridge.clock import Clock
from tg_bridge.logging_ import Logger

FEMALE_VOICE = "fa-IR-DilaraNeural"  # the owner picks one with /drive female|male (core/driving.py stores it)
MALE_VOICE = "fa-IR-FaridNeural"
EN_FEMALE_VOICE = "en-US-JennyNeural"
EN_MALE_VOICE = "en-US-GuyNeural"
_PERSIAN_RE = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
EDGE_TTS = "edge-tts"         # found on PATH (the unit's PATH has ~/.local/bin, where `uv tool install` puts it)
FFMPEG = "ffmpeg"
ATTEMPTS = 3
PAUSES = (3.0, 8.0)           # seconds before the 2nd and the 3rd attempt
SYNTH_TIMEOUT = 90            # seconds for one edge-tts run
ENCODE_TIMEOUT = 60           # seconds for one ffmpeg run
ERROR_CHARS = 200

Run = Callable[..., subprocess.CompletedProcess]


def voice_for_text(text: str, preferred_voice: str) -> str:
    """Switches between Persian and English neural voices when the text is clearly English."""
    fa_count = len(_PERSIAN_RE.findall(text))
    en_count = len(_LATIN_RE.findall(text))
    if fa_count == 0 and en_count >= 4:
        if preferred_voice == MALE_VOICE:
            return EN_MALE_VOICE
        if preferred_voice == FEMALE_VOICE:
            return EN_FEMALE_VOICE
    return preferred_voice


class Speech:
    """Synthesizes voice notes. run is subprocess.run (tests pass a fake); workdir holds the per-attempt folders."""

    def __init__(
        self,
        clock: Clock,
        logger: Logger,
        workdir: str | None = None,
        run: Run = subprocess.run,
        *,
        proxy: Callable[[], str | None] | None = None,
    ) -> None:
        self._clock = clock
        self._logger = logger
        self._workdir = workdir
        self._run = run
        self._proxy = proxy

    def synth(self, text: str, voice: str = FEMALE_VOICE) -> bytes | None:
        """The voice note of text in voice, or None when all ATTEMPTS failed (each failure is logged)."""
        chosen = voice_for_text(text, voice)
        for attempt in range(ATTEMPTS):
            if attempt:
                self._clock.sleep(PAUSES[min(attempt - 1, len(PAUSES) - 1)])
            try:
                return self._once(text, chosen)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self._logger.log(f"speech attempt {attempt + 1}/{ATTEMPTS} failed: {_detail(exc)}")
        return None

    def _once(self, text: str, voice: str) -> bytes:
        if self._workdir:
            os.makedirs(self._workdir, mode=0o700, exist_ok=True)
        proxy = self._proxy() if self._proxy is not None else None
        with tempfile.TemporaryDirectory(dir=self._workdir) as folder:
            source, mp3, ogg = (os.path.join(folder, name) for name in ("text.txt", "speech.mp3", "voice.ogg"))
            with open(source, "w", encoding="utf-8") as handle:
                handle.write(text)
            argv = [EDGE_TTS, "--voice", voice, "--file", source, "--write-media", mp3]
            self._call(argv, SYNTH_TIMEOUT, proxy=proxy)
            self._call([FFMPEG, "-loglevel", "error", "-y", "-i", mp3, "-c:a", "libopus", "-b:a", "32k", "-ac", "1",
                        ogg], ENCODE_TIMEOUT)
            with open(ogg, "rb") as handle:
                data = handle.read()
        if not data:
            raise ValueError("the voice file is empty")
        return data

    def _call(self, argv: Sequence[str], timeout: float, *, proxy: str | None = None) -> None:
        kwargs: dict[str, object] = {
            "check": True,
            "capture_output": True,
            "timeout": timeout,
            "stdin": subprocess.DEVNULL,
        }
        if proxy:
            env = dict(os.environ)
            env["HTTPS_PROXY"] = proxy
            env["HTTP_PROXY"] = proxy
            kwargs["env"] = env
        self._run(list(argv), **kwargs)


_CRED_URL_RE = re.compile(r"(https?://)[^@\s/]+@")


def _detail(exc: BaseException) -> str:
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, bytes) and stderr.strip():
        raw = stderr.decode("utf-8", "replace").strip().splitlines()[-1]
    else:
        raw = str(exc)
    return _CRED_URL_RE.sub(r"\1<redacted>@", raw)[:ERROR_CHARS]
