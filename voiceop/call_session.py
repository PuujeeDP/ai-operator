"""Нэг утасны дуудлагын бүх урсгал.

Сонсох (STT) → бодох (Claude) → ярих (TTS) хоолойг зэрэг ажиллуулж,
хүн шиг байлгах гол механизмууд:
  • Стриминг: Claude эхний өгүүлбэрээ бичмэгц дуу гарч эхэлнэ.
  • Barge-in: харилцагч яриаг таславал бот шууд дуугаа хураана.
  • Filler: хариулт удвал "Түр хүлээгээрэй" гэх мэт байгалийн завсар.
  • Чимээгүй байдал: харилцагч дуугүй болвол "Сонсож байна уу?" гэж асууна.
  • Түүх: бот юу хэлж амжсаныг яг таг санаж, тасалдсан хариултыг зөв бүртгэнэ.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import aiohttp

from .audiosocket import (
    KIND_AUDIO,
    KIND_DTMF,
    KIND_ERROR,
    KIND_HANGUP,
    KIND_UUID,
    AudioPlayer,
    encode_frame,
    read_frame,
)
from .config import Settings
from .llm import Brain
from .reply import Reply
from .stt import ScribeRealtimeSTT
from .tts import AudioCache, ElevenLabsTTS

log = logging.getLogger("call")

# Эдгээрийг хэлэхэд бот яриагаа таслахгүй — хүн "за, за" гэж сонсдог шиг
BACKCHANNELS = {
    "за", "за за", "тийм", "тийм ээ", "тиймээ", "аан", "аа", "өө", "мм", "ммм", "ok", "ок",
    "ойлголоо", "ойлгосон", "зүгээр", "болно", "ёо", "хм", "ахаа", "аха",
}


def is_backchannel(text: str) -> bool:
    norm = "".join(ch for ch in text.lower() if ch.isalpha() or ch == " ").strip()
    return norm in BACKCHANNELS


def norm_text(text: str) -> str:
    """Завсрын ба эцсийн текстийг харьцуулахад: том жижиг үсэг, цэг таслалыг үл тооно."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


_NEGATION = ("гүй", "үгүй", "биш", "битгий", "бүү")


def _negations(text: str) -> int:
    return sum(w.endswith(_NEGATION) or w in _NEGATION for w in text.split())


def same_question(a: str, b: str, threshold: float) -> bool:
    """Завсрын (a) ба эцсийн (b) текст нэг асуулт мөн эсэх (хоёул norm_text-ээр).

    Scribe эцсийн хувилбартаа ганц хоёр үг засдаг ("байрлаж байна" → "байрладаг вэ"),
    тиймээс ойролцоо тохирлыг зөвшөөрнө. Гэхдээ "цуцалмаар" / "цуцлахгүй" шиг үгүйсгэл
    зөрвөл хэчнээн төстэй ч өөр асуулт гэж үзнэ.
    """
    if a == b:
        return True
    if threshold >= 1 or _negations(a) != _negations(b):
        return False
    # Эхлэл ижил урт өгүүлбэрт тэмдэгтийн төстэй байдал өндөр гардаг тул нэмэгдсэн,
    # солигдсон үгсийг тусад нь тоолно (нөхцөл залгаврыг үл тоох үүднээс эхний 5 үсгээр)
    wa, wb = {w[:5] for w in a.split()}, {w[:5] for w in b.split()}
    if len(wa - wb) > 2 or len(wb - wa) > 2:
        return False
    return SequenceMatcher(None, a, b).ratio() >= threshold


def with_user(messages: list[dict], text: str) -> list[dict]:
    """CallSession._add("user", …)-тэй ижил дүрмээр шинэ жагсаалт буцаана (эхийг өөрчлөхгүй)."""
    out = [dict(m) for m in messages]
    if out and out[-1]["role"] == "user":
        out[-1]["content"] += " " + text
    else:
        out.append({"role": "user", "content": text})
    return out


@dataclass
class Speculation:
    key: str                 # norm_text(харилцагчийн текст)
    base: list[dict]         # эхлэх үеийн түүх — өөрчлөгдсөн бол ашиглахгүй
    reply: Reply


FILLERS = ["Түр хүлээгээрэй.", "За, нэг харъя.", "Мм, тэгье."]
REPROMPT = "Байна уу? Сонсож байна уу?"
IDLE_GOODBYE = "Холболт тасарсан бололтой. Дахин залгаарай, баярлалаа. Баяртай."
TIMEOUT_GOODBYE = "Уучлаарай, ярианы хугацаа дууслаа. Дахин залгаарай. Баяртай."


class CallSession:
    def __init__(
        self,
        cfg: Settings,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        http: aiohttp.ClientSession,
        brain: Brain,
        tts: ElevenLabsTTS,
        cache: AudioCache,
        routes: dict[str, str],
    ):
        self.cfg = cfg
        self.reader = reader
        self.writer = writer
        self.http = http
        self.brain = brain
        self.tts = tts
        self.cache = cache
        self.routes = routes

        self.uuid = "unknown"
        self.player = AudioPlayer(self._send)
        self.stt: Optional[ScribeRealtimeSTT] = None
        self.messages: list[dict] = []
        self.pending_user = ""
        self.response_task: Optional[asyncio.Task] = None
        self.heard: list[str] = []          # энэ ээлжинд харилцагч сонссон өгүүлбэрүүд
        self.last_user_activity = time.monotonic()
        self.started = time.monotonic()
        self.reprompts = 0
        self.closing = False
        self.transcript_path: Optional[Path] = None
        self.spec: Optional[Speculation] = None
        self._spec_timer: Optional[asyncio.Task] = None
        self._spec_timer_key = ""

    # ------------------------------------------------------------------ I/O
    def _send(self, data: bytes) -> None:
        if not self.writer.is_closing():
            self.writer.write(data)

    def _log(self, who: str, text: str) -> None:
        log.info("[%s] %s: %s", self.uuid[:8], who, text)
        if self.transcript_path:
            with self.transcript_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 2), "who": who, "text": text},
                                   ensure_ascii=False) + "\n")

    def _add(self, role: str, text: str) -> None:
        """Түүхэнд нэмнэ. Ижил role дараалвал нэгтгэнэ (Claude-ийн шаардлага)."""
        if not text:
            return
        if self.messages and self.messages[-1]["role"] == role:
            self.messages[-1]["content"] += " " + text
        else:
            self.messages.append({"role": role, "content": text})

    # --------------------------------------------------------------- main
    async def run(self) -> None:
        first = await read_frame(self.reader)
        if first.kind == KIND_UUID:
            self.uuid = first.uuid
        self.cfg.transcripts_dir.mkdir(parents=True, exist_ok=True)
        self.transcript_path = self.cfg.transcripts_dir / f"{self.uuid}.jsonl"
        log.info("Дуудлага эхэллээ %s", self.uuid)

        self.player.start()
        self.stt = ScribeRealtimeSTT(self.cfg, self.http, self.on_partial, self.on_final)
        greeting = self.cfg.greeting_text()
        # Мэндчилгээ ба STT холболтыг зэрэг бэлдэнэ — утас авмагц шууд ярина
        greet_pcm, _ = await asyncio.gather(self.cache.get(greeting), self.stt.connect())
        self.messages = [{"role": "user", "content": "(Харилцагч залгаж, утас холбогдлоо.)"}]
        self._add("assistant", greeting)
        self._log("bot", greeting)
        self.player.play(greet_pcm)

        self.recording: bytearray | None = bytearray() if self.cfg.record_calls else None
        watchdog = asyncio.create_task(self._watchdog())
        try:
            while not self.closing:
                frame = await read_frame(self.reader)
                if frame.kind == KIND_AUDIO:
                    if self.recording is not None:
                        self.recording.extend(frame.payload)
                    await self.stt.send_audio(frame.payload)
                elif frame.kind == KIND_DTMF:
                    await self.on_dtmf(frame.payload.decode(errors="ignore"))
                elif frame.kind == KIND_HANGUP:
                    log.info("Харилцагч утсаа таслав")
                    break
                elif frame.kind == KIND_ERROR:
                    log.warning("AudioSocket алдаа: %r", frame.payload)
                    break
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        finally:
            self.closing = True
            watchdog.cancel()
            self._drop_spec()
            if self.response_task:
                self.response_task.cancel()
            await self.player.stop()
            await self.stt.close()
            if not self.writer.is_closing():
                self.writer.close()
            if self.recording:
                self._save_recording()
            log.info("Дуудлага дууслаа %s (%.0f сек, өгүүлбэр дундах дуу тасалдал: %d удаа, %.0fмс)",
                     self.uuid, time.monotonic() - self.started,
                     self.player.underflows, self.player.underflow_ms)

    def _save_recording(self) -> None:
        path = self.cfg.transcripts_dir / f"{self.uuid}.wav"
        try:
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
                w.writeframes(bytes(self.recording))
            log.info("Харилцагчийн дууг хадгаллаа: %s", path)
        except OSError as e:
            log.warning("Бичлэг хадгалж чадсангүй: %s", e)

    # --------------------------------------------------------- STT events
    def _bot_busy(self) -> bool:
        return self.player.is_playing or (self.response_task is not None and not self.response_task.done())

    async def on_partial(self, text: str) -> None:
        self.last_user_activity = time.monotonic()
        if (self._bot_busy() and len(text) >= self.cfg.barge_in_min_chars
                and not is_backchannel(text)):
            await self.barge_in()
        if not self._bot_busy():
            self._schedule_spec(text)

    async def on_final(self, text: str) -> None:
        if self.closing:
            return
        self.last_user_activity = time.monotonic()
        self.reprompts = 0
        if self._bot_busy() and is_backchannel(text):
            self._log("user(backchannel)", text)
            self._drop_spec()
            return
        self._log("user", text)
        await self.barge_in()
        self.pending_user = (self.pending_user + " " + text).strip()
        self.response_task = asyncio.create_task(self.respond())

    async def on_dtmf(self, digit: str) -> None:
        self._log("dtmf", digit)
        if digit == "0":
            await self.barge_in()
            await self.finish("transfer", "Таныг ажилтан руу холбож байна. Түр хүлээнэ үү.")

    async def barge_in(self) -> None:
        """Бот ярьж байхад харилцагч яривал шууд зогсоно."""
        if self.player.is_playing:
            log.info("[%s] barge-in", self.uuid[:8])
        self.player.clear()
        task = self.response_task
        if task and not task.done():
            task.cancel()
            try:
                await task  # түүхийг зөв бичиж дуусахыг хүлээнэ
            except BaseException:
                pass
        self.player.clear()

    # -------------------------------------------------------- speculation
    def _drop_spec(self) -> None:
        if self._spec_timer:
            self._spec_timer.cancel()
            self._spec_timer = None
        self._spec_timer_key = ""
        if self.spec:
            self.spec.reply.cancel()
            self.spec = None

    def _schedule_spec(self, partial: str) -> None:
        """Харилцагч түр зогсмогц завсрын текстээр хариултыг урьдчилан бэлдэж эхэлнэ."""
        if self.cfg.speculative_delay <= 0 or self.closing:
            return
        full = (self.pending_user + " " + partial).strip()
        key = norm_text(full)
        if (self.spec and self.spec.key == key) or self._spec_timer_key == key:
            return  # ижил текст — аль хэдийн бэлдэж байна
        self._drop_spec()
        self._spec_timer_key = key
        self._spec_timer = asyncio.create_task(self._start_spec_later(full, key))

    async def _start_spec_later(self, full: str, key: str) -> None:
        await asyncio.sleep(self.cfg.speculative_delay)
        self._spec_timer = None
        self._spec_timer_key = ""
        if self.closing or self._bot_busy():
            return
        base = [dict(m) for m in self.messages]
        self.spec = Speculation(key, base, Reply(self.brain, self.tts, with_user(base, full)))

    def _take_spec(self, user_text: str) -> Optional[Reply]:
        spec = self.spec
        self.spec = None
        self._drop_spec()
        if (spec and spec.base == self.messages
                and same_question(spec.key, norm_text(user_text), self.cfg.speculative_match)):
            if spec.key != norm_text(user_text):
                log.info("[%s] урьдчилсан хариулт ойролцоо тохирлоор: %r ≈ %r", self.uuid[:8],
                         spec.key, norm_text(user_text))
            return spec.reply
        if spec:
            spec.reply.cancel()
            log.info("[%s] урьдчилсан хариулт таарсангүй: %r ≠ %r", self.uuid[:8],
                     spec.key, norm_text(user_text))
        return None

    # ----------------------------------------------------------- respond
    async def respond(self) -> None:
        t_commit = time.monotonic()
        user_text, self.pending_user = self.pending_user, ""
        reply = self._take_spec(user_text)
        speculative = reply is not None
        self._add("user", user_text)
        if reply is None:
            reply = Reply(self.brain, self.tts, list(self.messages))
        self.heard = []
        first_audio = asyncio.Event()
        completed = False

        def log_latency() -> None:
            parts = [f"{k}={(v - t_commit) * 1000:+.0f}мс" for k, v in reply.marks.items()]
            parts.append(f"тоглосон={(time.monotonic() - t_commit) * 1000:+.0f}мс")
            log.info("[%s] хоцролт (ээлж дууссанаас)%s: %s", self.uuid[:8],
                     " [урьдчилсан]" if speculative else "", " ".join(parts))

        async def speak() -> None:
            while (item := await reply.items.get()) is not None:
                s, audio = item
                seg = self.player.open_segment(on_done=lambda s=s: self.heard.append(s))
                try:
                    while (pcm := await audio.get()) is not None:
                        if not first_audio.is_set():
                            first_audio.set()
                            log_latency()
                        seg.feed(pcm)
                        self.player.poke()
                finally:
                    seg.close()
                    self.player.poke()
            if reply.error:
                raise reply.error

        async def filler() -> None:
            # Өгүүлбэр бэлэн болсон бол дуу ~300мс-д гарна — filler хэлбэл жинхэнэ
            # хариулт filler-ийн араас хойшилно, тиймээс хэлэхгүй.
            try:
                await asyncio.wait_for(reply.has_sentence.wait(), self.cfg.filler_after)
            except asyncio.TimeoutError:
                text = random.choice(FILLERS)
                self.player.play(await self.cache.get(text), front=True,
                                 on_done=lambda: self.heard.insert(0, text))

        filler_task = asyncio.create_task(filler())
        try:
            await speak()
            await self.player.wait_idle()
            completed = True
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("Хариулт үүсгэхэд алдаа")
            self.player.play(await self.cache.get("Уучлаарай, дахиад хэлээд өгөөч?"))
        finally:
            reply.cancel()
            filler_task.cancel()
            # Зөвхөн харилцагчийн бодитоор сонссон хэсгийг түүхэнд бичнэ
            said = " ".join(self.heard)
            if said:
                if not completed:
                    said += " —(харилцагч яриаг таслав)"
                self._add("assistant", said)
                self._log("bot", said)

        if completed:
            for t in reply.tools:
                self._log("tool", f"{t.name} {json.dumps(t.input, ensure_ascii=False)}")
                if t.name == "transfer_to_human":
                    await self.finish("transfer")
                elif t.name == "end_call":
                    await self.finish("hangup")

    async def say(self, text: str) -> None:
        self._add("assistant", text)
        self._log("bot", text)
        self.player.play(await self.cache.get(text))

    async def finish(self, route: str, last_words: str = "") -> None:
        """Ярианы эцэст Asterisk руу хаана үргэлжлүүлэхийг заагаад сокетыг хаана."""
        self.routes[self.uuid] = route
        if last_words:
            await self.say(last_words)
        await self.player.wait_idle()
        await asyncio.sleep(0.3)
        self._log("route", route)
        self.closing = True
        self._send(encode_frame(KIND_HANGUP))
        try:
            await self.writer.drain()
        except ConnectionError:
            pass
        self.writer.close()

    # ---------------------------------------------------------- watchdog
    async def _watchdog(self) -> None:
        while not self.closing:
            await asyncio.sleep(0.5)
            now = time.monotonic()
            if now - self.started > self.cfg.max_call_seconds:
                await self.barge_in()
                await self.finish("hangup", TIMEOUT_GOODBYE)
                return
            if self._bot_busy() or self.pending_user:
                continue
            quiet = now - max(self.last_user_activity, self.player.last_audio_end)
            if quiet > self.cfg.idle_reprompt:
                self.reprompts += 1
                if self.reprompts <= 2:
                    await self.say(REPROMPT)
                else:
                    await self.finish("hangup", IDLE_GOODBYE)
                    return
