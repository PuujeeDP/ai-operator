"""Яриа таних: ElevenLabs Scribe realtime (монгол хэл дэмждэг).

Asterisk-аас ирсэн 8кГц PCM-ийг шууд websocket-оор дамжуулж,
partial (завсрын) болон committed (эцсийн) текстийг callback-аар буцаана.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Awaitable, Callable, Optional
from urllib.parse import urlencode

import aiohttp

from .config import Settings

log = logging.getLogger("stt")

TextCallback = Callable[[str], Awaitable[None]]

# 40мс тутамд нэг удаа илгээнэ (20мс-ийн 2 frame) — хоцролт ба мессежийн тооны тэнцвэр
SEND_BATCH_BYTES = 640


class ScribeRealtimeSTT:
    URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"

    def __init__(
        self,
        cfg: Settings,
        session: aiohttp.ClientSession,
        on_partial: TextCallback,
        on_final: TextCallback,
    ):
        self.cfg = cfg
        self.http = session
        self.on_partial = on_partial
        self.on_final = on_final
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._buf = bytearray()
        self._reader: Optional[asyncio.Task] = None

    async def connect(self) -> None:
        params = {
            "model_id": self.cfg.stt_model,
            "audio_format": "pcm_8000",
            "language_code": self.cfg.language,
            "commit_strategy": "vad",
            "vad_silence_threshold_secs": self.cfg.end_of_turn_silence,
            "min_speech_duration_ms": 150,
        }
        url = f"{self.URL}?{urlencode(params)}"
        self._ws = await self.http.ws_connect(
            url, headers={"xi-api-key": self.cfg.elevenlabs_api_key}, heartbeat=15
        )
        self._reader = asyncio.create_task(self._read_loop())

    async def send_audio(self, pcm: bytes) -> None:
        self._buf.extend(pcm)
        if len(self._buf) >= SEND_BATCH_BYTES and self._ws and not self._ws.closed:
            chunk, self._buf = bytes(self._buf), bytearray()
            await self._ws.send_str(
                json.dumps(
                    {
                        "message_type": "input_audio_chunk",
                        "audio_base_64": base64.b64encode(chunk).decode(),
                    }
                )
            )

    async def _read_loop(self) -> None:
        assert self._ws
        async for msg in self._ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                if msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                    break
                continue
            data = json.loads(msg.data)
            kind = data.get("message_type")
            text = (data.get("text") or "").strip()
            try:
                if kind == "partial_transcript" and text:
                    await self.on_partial(text)
                elif kind == "committed_transcript" and text:
                    await self.on_final(text)
                elif kind == "session_started":
                    log.info("STT session %s", data.get("session_id"))
                elif kind and ("error" in kind or kind == "rate_limited"):
                    log.error("STT алдаа: %s", data)
            except Exception:
                log.exception("STT callback алдаа")
        log.info("STT холболт хаагдлаа")

    async def close(self) -> None:
        if self._ws and not self._ws.closed:
            await self._ws.close()
        if self._reader:
            self._reader.cancel()
