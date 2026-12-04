"""Нэг хариултыг бэлдэх хоолой: Claude → өгүүлбэр → TTS дуу.

Тоглуулагчаас хамааралгүй тул харилцагч ярьж дуусахаас ӨМНӨ (завсрын
текстээр) урьдчилан эхлүүлж болно. Ээлж баталгаажихад бэлэн болсон
дууг шууд тоглуулна — VAD-ын чимээгүйг хүлээх хугацаа хариултын
хоцролтод нэмэгдэхээ болино.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from .llm import Brain, ToolCall
from .text_chunker import SentenceChunker
from .tts import ElevenLabsTTS

# (өгүүлбэр, тухайн өгүүлбэрийн PCM-ийн дараалал; None = төгсгөл)
Item = tuple[str, "asyncio.Queue[Optional[bytes]]"]


def last_assistant_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m["role"] == "assistant":
            return m["content"]
    return ""


class Reply:
    def __init__(self, brain: Brain, tts: ElevenLabsTTS, messages: list[dict]):
        self.brain = brain
        self.tts = tts
        self.messages = messages
        self.items: asyncio.Queue[Optional[Item]] = asyncio.Queue()
        self.tools: list[ToolCall] = []
        self.error: Optional[BaseException] = None
        self.marks: dict[str, float] = {}   # үе шат бүрийн monotonic цаг
        self.has_sentence = asyncio.Event()  # эхний өгүүлбэр TTS руу явсан — дуу удахгүй гарна
        self.task = asyncio.create_task(self._run())

    def _mark(self, name: str) -> None:
        self.marks.setdefault(name, time.monotonic())

    def cancel(self) -> None:
        self.task.cancel()

    async def _run(self) -> None:
        sentences: asyncio.Queue[Optional[str]] = asyncio.Queue()
        prev = last_assistant_text(self.messages)

        async def produce() -> None:
            chunker = SentenceChunker()
            try:
                async for ev in self.brain.respond(self.messages):
                    if isinstance(ev, ToolCall):
                        self.tools.append(ev)
                        continue
                    self._mark("llm")
                    for s in chunker.push(ev):
                        self._mark("sentence")
                        self.has_sentence.set()
                        await sentences.put(s)
                for s in chunker.flush():
                    self._mark("sentence")
                    self.has_sentence.set()
                    await sentences.put(s)
            finally:
                await sentences.put(None)

        async def synth() -> None:
            spoken: list[str] = []
            while (s := await sentences.get()) is not None:
                audio: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
                await self.items.put((s, audio))
                try:
                    async for pcm in self.tts.stream(s, previous_text=" ".join([prev, *spoken])):
                        self._mark("tts")
                        audio.put_nowait(pcm)
                finally:
                    audio.put_nowait(None)
                spoken.append(s)

        try:
            await asyncio.gather(produce(), synth())
        except asyncio.CancelledError:
            raise
        except Exception as e:  # тоглуулах тал дээр дахин шидэгдэнэ
            self.error = e
        finally:
            self.items.put_nowait(None)
