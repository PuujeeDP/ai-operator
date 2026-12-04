"""Дуу хоолой: ElevenLabs TTS стриминг, шууд 8кГц PCM (утасны формат).

eleven_v4_turbo нь монгол хэл дэмждэг, ~100мс хоцролттой.
Хүн шиг сонсогдуулахын тулд previous_text дамжуулж өгүүлбэр хоорондын
аялгууг тасралтгүй байлгана.
"""
from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

import aiohttp

from .config import Settings

log = logging.getLogger("tts")


class ElevenLabsTTS:
    BASE_URL = "https://api.elevenlabs.io"
    # Өгөгдөл ийм удаан (сек) ирэхгүй бол урсгал гацсан гэж үзнэ. Үгүй бол өгүүлбэрийн
    # сегмент хаагдахгүй, тоглуулагч үүрд хүлээж бот чимээгүй болдог.
    READ_TIMEOUT = 3.0

    def __init__(self, cfg: Settings, session: aiohttp.ClientSession):
        self.cfg = cfg
        self.http = session

    async def stream(self, text: str, previous_text: str = "") -> AsyncIterator[bytes]:
        """Нэг өгүүлбэрийн PCM. Гацвал эсвэл холболт тасарвал алдааг логлоод зогсоно.

        Нэг ч байт ирээгүй байхад гацсан бол нэг удаа дахин оролдоно (дууны
        дунд тасарсан бол дахин эхлүүлбэл давхардана — тиймээс тэр үед зогсоно).
        """
        for attempt in (1, 2):
            sent = False
            try:
                async for pcm in self._stream_once(text, previous_text):
                    sent = True
                    yield pcm
                return
            except (asyncio.TimeoutError, aiohttp.ClientError) as e:
                log.error("TTS урсгал тасарлаа (%s, оролдлого %d, дуу эхэлсэн=%s): %.40s…",
                          type(e).__name__, attempt, sent, text)
                if sent:
                    return

    async def _stream_once(self, text: str, previous_text: str) -> AsyncIterator[bytes]:
        url = f"{self.BASE_URL}/v1/text-to-speech/{self.cfg.voice_id}/stream?output_format=pcm_8000"
        body = {
            "text": text,
            "model_id": self.cfg.tts_model,
            "language_code": self.cfg.language,
            "voice_settings": {
                "stability": self.cfg.tts_stability,
                "similarity_boost": self.cfg.tts_similarity,
                "style": self.cfg.tts_style,
                "use_speaker_boost": True,
                "speed": self.cfg.tts_speed,
            },
        }
        if previous_text:
            body["previous_text"] = previous_text[-500:]
        headers = {"xi-api-key": self.cfg.elevenlabs_api_key, "Content-Type": "application/json"}
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=self.READ_TIMEOUT)
        async with self.http.post(url, json=body, headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                err = await resp.text()
                log.error("TTS алдаа %s: %s", resp.status, err[:300])
                return
            carry = b""
            async for chunk in resp.content.iter_any():
                data = carry + chunk
                # 16-bit sample хагаслагдахгүй байхаар тэгш урттай болгоно
                cut = len(data) - (len(data) % 2)
                carry = data[cut:]
                if cut:
                    yield data[:cut]

    async def synthesize(self, text: str) -> bytes:
        out = bytearray()
        async for pcm in self.stream(text):
            out.extend(pcm)
        return bytes(out)


class AudioCache:
    """Мэндчилгээ, "түр хүлээгээрэй" зэрэг байнга хэлэх үгсийг нэг удаа үүсгээд хадгална."""

    def __init__(self, tts: ElevenLabsTTS):
        self.tts = tts
        self._store: dict[str, bytes] = {}

    async def get(self, text: str) -> bytes:
        if text in self._store:
            return self._store[text]
        pcm = await self.tts.synthesize(text)
        if pcm:  # алдаа гарвал хоосон дууг кэшлэхгүй — дараагийн удаа дахин оролдоно
            self._store[text] = pcm
        return pcm
