"""Яриа таних: ElevenLabs Scribe realtime (монгол хэл дэмждэг).

Asterisk-аас ирсэн 8кГц PCM-ийг шууд websocket-оор дамжуулж,
partial (завсрын) болон committed (эцсийн) текстийг callback-аар буцаана.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from difflib import SequenceMatcher
from typing import Awaitable, Callable, Optional
from urllib.parse import urlencode

import aiohttp

from .config import Settings

log = logging.getLogger("stt")

TextCallback = Callable[[str], Awaitable[None]]

# 40мс тутамд нэг удаа илгээнэ (20мс-ийн 2 frame) — хоцролт ба мессежийн тооны тэнцвэр
SEND_BATCH_BYTES = 640

# Энэ ярианд ихэвчлэн гардаг үгс — яриа танигч эдгээрийг илүүд үзнэ ("сонгууль" биш "сунгуулах").
# Хязгаар: 100 үг, нийт 1000 тэмдэгт. Энгийн яриаг ("баярлалаа" г.м.) БҮҮ нэм — ойролцоо дуудлагатай
# өөр үгийг тэр рүү хазайлгадаг ("Байна уу?" → "Баярлалаа").
KEYTERMS = [
    "програм", "программ", "сунгуулах", "сунгах", "код", "Мэжик Файнанс", "Мэжик клауд", "мэжикгрүп",
    "нягтлан", "данс", "дансны дугаар", "төлбөр", "нэхэмжлэх", "хагас жил", "жилээр", "үнэ", "НӨАТ",
    "НДШ", "тайлан", "журнал", "цалин", "Эксел", "лиценз", "имэйл", "хүсэлт", "суулгах", "гацах",
    "нээгдэхгүй", "үндсэн хөрөнгө", "бараа материал", "ажлын хүснэгт", "санхүүгийн тайлан", "авлага",
    "өглөг", "компьютер", "оффис", "хаяг", "ажилтан", "заавар",
]


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def is_stale_partial(partial: str, last_final: str) -> bool:
    """Сүүлийн эцсийн текстийн эхлэл (эсвэл яг өөрөө) бол хуучин яриаг давтаж байна."""
    if not last_final:
        return False
    p, f = _norm(partial), _norm(last_final)
    if not p:
        return False
    if f.startswith(p):
        return True
    # Бичлэг нь бага зэрэг зөрсөн ч ("офис"/"оффис") бүх үг нь өмнөх өгүүлбэрт байвал хуучин яриа
    pw, fw = p.split(), f.split()
    if len(pw) > len(fw):
        return False
    def near(w: str, last: bool) -> bool:   # сүүлийн үг дутуу байж болно ("б" → "байрладаг")
        return any(x.startswith(w) or SequenceMatcher(None, w, x).ratio() >= 0.75 for x in fw) if last \
            else any(SequenceMatcher(None, w, x).ratio() >= 0.75 for x in fw)
    return all(near(w, i == len(pw) - 1) for i, w in enumerate(pw))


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
        # scribe_v3_live commit хийсний дараа ч өмнөх өгүүлбэрийнхээ эхлэлийг ("Танай") partial
        # болгон давтан илгээдэг. Үүнийг харилцагч дахин ярьж байна гэж ойлговол ботын хариулт
        # тасарна — тиймээс сүүлд commit хийсэн текстийн эхлэл болох partial-ыг үл тооно.
        self._last_final = ""

    async def connect(self) -> None:
        params = {
            "model_id": self.cfg.stt_model,
            "audio_format": "pcm_8000",
            "language_code": self.cfg.language,
            "commit_strategy": "vad",
            "vad_silence_threshold_secs": self.cfg.end_of_turn_silence,
            "min_speech_duration_ms": 150,
        }
        url = f"{self.URL}?{urlencode(params)}" + "".join("&" + urlencode({"keyterms": k}) for k in KEYTERMS)
        self._ws = await self.http.ws_connect(
            url, headers={"xi-api-key": self.cfg.elevenlabs_api_key}, heartbeat=15
        )
        self._reader = asyncio.create_task(self._read_loop())

    async def send_audio(self, pcm: bytes) -> None:
        self._buf.extend(pcm)
        if len(self._buf) >= SEND_BATCH_BYTES and self._ws and not self._ws.closed:
            chunk, self._buf = bytes(self._buf), bytearray()
            msg = {
                "message_type": "input_audio_chunk",
                "audio_base_64": base64.b64encode(chunk).decode(),
                "commit": False,
                "sample_rate": 8000,
            }
            await self._ws.send_str(json.dumps(msg))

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
                    if not is_stale_partial(text, self._last_final):
                        self._last_final = ""   # шинэ яриа эхэлсэн
                        await self.on_partial(text)
                elif kind == "committed_transcript" and text:
                    self._last_final = text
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
