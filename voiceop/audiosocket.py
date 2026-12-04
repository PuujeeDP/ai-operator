"""Asterisk AudioSocket протокол ба гаралтын аудио тоглуулагч.

Frame бүтэц: [kind:1 байт][length:2 байт big-endian][payload]
Аудио: signed linear 16-bit little-endian, 8000 Hz, mono. 20мс = 320 байт.
"""
from __future__ import annotations

import asyncio
import time
import uuid as uuidlib
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

KIND_HANGUP = 0x00
KIND_UUID = 0x01
KIND_DTMF = 0x03
KIND_AUDIO = 0x10
KIND_ERROR = 0xFF

SAMPLE_RATE = 8000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * 2 * FRAME_MS // 1000  # 320


@dataclass
class Frame:
    kind: int
    payload: bytes

    @property
    def uuid(self) -> str:
        return str(uuidlib.UUID(bytes=self.payload))


def encode_frame(kind: int, payload: bytes = b"") -> bytes:
    if len(payload) > 0xFFFF:
        raise ValueError("payload хэт урт")
    return bytes([kind]) + len(payload).to_bytes(2, "big") + payload


async def read_frame(reader: asyncio.StreamReader) -> Frame:
    header = await reader.readexactly(3)
    length = int.from_bytes(header[1:3], "big")
    payload = await reader.readexactly(length) if length else b""
    return Frame(header[0], payload)


@dataclass
class Segment:
    """Нэг өгүүлбэрийн аудио. TTS стримлэх явцад data-д нэмэгдэнэ."""
    on_done: Optional[Callable[[], None]] = None
    data: bytearray = field(default_factory=bytearray)
    closed: bool = False
    started: bool = False

    def feed(self, pcm: bytes) -> None:
        self.data.extend(pcm)

    def close(self) -> None:
        self.closed = True


class AudioPlayer:
    """Гарах аудиог яг 20мс-ийн хэмнэлээр Asterisk руу илгээнэ.

    clear() — тоглуулж буй бүх зүйлийг шууд зогсооно (barge-in).
    Segment.on_done — тухайн өгүүлбэрийг хэрэглэгч бүрэн сонссон үед дуудагдана.
    """

    def __init__(self, send: Callable[[bytes], None]):
        self._send = send
        self._queue: deque[Segment] = deque()
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._task: Optional[asyncio.Task] = None
        self.last_audio_end = time.monotonic()
        self.frames_sent = 0
        # Өгүүлбэр тоглож байхад TTS-ийн өгөгдөл дутсан (утсанд үг тасалдаж сонсогдоно)
        self.underflows = 0
        self.underflow_ms = 0.0

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except BaseException:
                pass

    @property
    def is_playing(self) -> bool:
        return not self._idle.is_set()

    def open_segment(self, on_done: Optional[Callable[[], None]] = None) -> Segment:
        seg = Segment(on_done=on_done)
        self._queue.append(seg)
        self._idle.clear()
        self._wake.set()
        return seg

    def play(self, pcm: bytes, on_done: Optional[Callable[[], None]] = None,
             front: bool = False) -> Segment:
        """Бэлэн аудио тоглуулна. front=True бол дарааллын хамгийн урд (filler)."""
        seg = Segment(on_done=on_done)
        seg.feed(pcm)
        seg.close()
        if front and self._queue and self._queue[0].started:
            self._queue.insert(1, seg)   # тоглож буй өгүүлбэрийг таслахгүй
        elif front:
            self._queue.appendleft(seg)
        else:
            self._queue.append(seg)
        self._idle.clear()
        self._wake.set()
        return seg

    def poke(self) -> None:
        self._wake.set()

    def clear(self) -> None:
        self._queue.clear()
        self._mark_idle()

    def _mark_idle(self) -> None:
        if not self._idle.is_set():
            self._idle.set()
            self.last_audio_end = time.monotonic()

    async def wait_idle(self) -> None:
        await self._idle.wait()

    async def _sleep_or_wake(self, timeout: float) -> None:
        self._wake.clear()
        try:
            await asyncio.wait_for(self._wake.wait(), timeout)
        except asyncio.TimeoutError:
            pass

    async def _run(self) -> None:
        next_t = time.monotonic()
        while True:
            if not self._queue:
                self._mark_idle()
                await self._sleep_or_wake(1.0)
                next_t = time.monotonic()
                continue

            seg = self._queue[0]
            if seg.data:
                seg.started = True
            if len(seg.data) >= FRAME_BYTES:
                chunk = bytes(seg.data[:FRAME_BYTES])
                del seg.data[:FRAME_BYTES]
            elif seg.closed:
                chunk = bytes(seg.data).ljust(FRAME_BYTES, b"\x00") if seg.data else b""
                seg.data.clear()
                self._queue.popleft()
                if chunk:
                    self._emit(chunk)
                    next_t = await self._pace(next_t)
                if seg.on_done:
                    try:
                        seg.on_done()
                    except Exception:
                        pass
                continue
            else:
                # Стрим үргэлжилж байгаа ч өгөгдөл хүрэлцэхгүй — түр хүлээнэ
                waited = time.monotonic()
                await self._sleep_or_wake(0.02)
                if seg.started and self._queue and self._queue[0] is seg:
                    self.underflows += 1
                    self.underflow_ms += (time.monotonic() - waited) * 1000
                next_t = time.monotonic()
                continue

            self._emit(chunk)
            next_t = await self._pace(next_t)

    def _emit(self, chunk: bytes) -> None:
        self._send(encode_frame(KIND_AUDIO, chunk))
        self.frames_sent += 1

    @staticmethod
    async def _pace(next_t: float) -> float:
        next_t += FRAME_MS / 1000
        delay = next_t - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
            return next_t
        return time.monotonic()
