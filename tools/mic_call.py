"""Микрофон, чанга яригчаар бот руу "залгаж" өөрөө ярилцах хэрэгсэл (Asterisk-гүйгээр).

Нэг удаа суулгана:        pip install sounddevice numpy
Эхлээд серверээ асаана:   python -m voiceop
Дараа нь:                 python tools/mic_call.py

Анхдагчаар бот ярьж байх үед микрофоныг хаадаг. Чанга яригчаас гарсан ботын дуу
микрофонд орж, бот өөрийгөө "яриа тасаллаа" гэж ойлгохоос сэргийлэх зорилготой.
Чихэвч зүүсэн бол --barge-in гэж өгнө. Тэгвэл бот ярьж байхад нь яриаг нь таслах
боломжтой болно (жинхэнэ утас шиг).

Төхөөрөмжийн жагсаалт:  python tools/mic_call.py --list
Тасалгах:               Ctrl+C
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voiceop.audiosocket import (  # noqa: E402
    FRAME_BYTES, KIND_AUDIO, KIND_HANGUP, KIND_UUID, encode_frame, read_frame,
)

RATE = 8000
FRAME = FRAME_BYTES // 2          # 160 sample = 20мс
SILENCE = b"\x00" * FRAME_BYTES
BOT_VOICE_LEVEL = 300             # үүнээс чанга frame-ийг "бот ярьж байна" гэж үзнэ
MUTE_TAIL = 0.4                   # бот дуусаад микрофоныг ийм удаан хаалттай байлгана (цуурай)


class Player:
    """Серверээс ирсэн дууг чанга яригчаар тоглуулна."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.last_voice = 0.0
        self.played = bytearray()   # --record: чанга яригчаар гарсан дуу

    def push(self, pcm: bytes) -> None:
        with self.lock:
            self.buf.extend(pcm)

    def callback(self, outdata, frames, _time, _status) -> None:
        n = frames * 2
        with self.lock:
            chunk = bytes(self.buf[:n])
            del self.buf[:n]
        chunk += b"\x00" * (n - len(chunk))
        self.played.extend(chunk)
        a = np.frombuffer(chunk, dtype=np.int16)
        if a.size and np.abs(a).max() > BOT_VOICE_LEVEL:
            self.last_voice = time.monotonic()
        outdata[:] = a.reshape(-1, 1)

    def speaking(self) -> bool:
        return time.monotonic() - self.last_voice < MUTE_TAIL


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9092)
    ap.add_argument("--barge-in", action="store_true",
                    help="Бот ярьж байхад ч микрофоныг нээлттэй байлгах (чихэвчтэй үед)")
    ap.add_argument("--in", dest="indev", help="Микрофоны дугаар эсвэл нэр (--list)")
    ap.add_argument("--out", dest="outdev", help="Чанга яригчийн дугаар эсвэл нэр (--list)")
    ap.add_argument("--gain", type=float, default=1.0, help="Микрофоны дууг өсгөх (жишээ 2.0)")
    ap.add_argument("--record", help="Яриаг stereo WAV болгон хадгалах (зүүн: та, баруун: бот)")
    ap.add_argument("--list", action="store_true", help="Аудио төхөөрөмжүүдийг харуулах")
    args = ap.parse_args()

    if args.list:
        print(sd.query_devices())
        return

    def dev(x):
        return int(x) if x and x.isdigit() else x

    loop = asyncio.get_running_loop()
    mic_q: asyncio.Queue[bytes] = asyncio.Queue()
    player = Player()
    sent = bytearray()   # --record: сервер рүү илгээсэн микрофоны дуу
    level = [0]

    def mic_cb(indata, _frames, _time, _status) -> None:
        a = indata[:, 0]
        if args.gain != 1.0:
            a = np.clip(a.astype(np.float32) * args.gain, -32768, 32767).astype(np.int16)
        level[0] = int(np.abs(a).max()) if a.size else 0
        loop.call_soon_threadsafe(mic_q.put_nowait, a.tobytes())

    try:
        reader, writer = await asyncio.open_connection(args.host, args.port)
    except OSError:
        raise SystemExit(f"Сервертэй холбогдсонгүй ({args.host}:{args.port}). "
                         "Эхлээд `python -m voiceop`-оор серверээ асаана уу.")
    writer.write(encode_frame(KIND_UUID, uuid.uuid4().bytes))
    await writer.drain()

    mic = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME,
                         device=dev(args.indev), callback=mic_cb)
    spk = sd.OutputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME,
                          device=dev(args.outdev), callback=player.callback)
    mode = "чихэвч горим: ботын яриаг тасалж болно" if args.barge_in else \
        "бот ярьж байхад микрофон хаалттай (чихэвчтэй бол --barge-in)"
    print(f"📞 Холбогдлоо. Ярьж эхэлнэ үү — {mode}. Дуусгах: Ctrl+C\n")

    hung_up = asyncio.Event()

    async def recv() -> None:
        try:
            while True:
                f = await read_frame(reader)
                if f.kind == KIND_AUDIO:
                    player.push(f.payload)
                elif f.kind == KIND_HANGUP:
                    break
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        hung_up.set()

    async def send() -> None:
        shown = 0.0
        while not hung_up.is_set():
            pcm = await mic_q.get()
            muted = not args.barge_in and player.speaking()
            for i in range(0, len(pcm), FRAME_BYTES):
                part = pcm[i:i + FRAME_BYTES]
                if muted:
                    part = SILENCE[:len(part)]
                sent.extend(part)
                writer.write(encode_frame(KIND_AUDIO, part))
            await writer.drain()
            now = time.monotonic()
            if now - shown > 0.1:   # микрофоны түвшин (дуу орж байгааг харах)
                shown = now
                bar = "🔇 бот ярьж байна" if muted else "🎤 " + "█" * min(level[0] // 600, 30)
                print(f"\r{bar:<40}", end="", flush=True)

    with mic, spk:
        tasks = [asyncio.create_task(recv()), asyncio.create_task(send())]
        try:
            await hung_up.wait()
            while player.buf:          # ботын сүүлийн үгийг тоглуулж дуусгана
                await asyncio.sleep(0.1)
            print("\n📴 Бот утсаа таслав.")
        finally:
            for t in tasks:
                t.cancel()
            try:
                writer.write(encode_frame(KIND_HANGUP, b""))
                await writer.drain()
                writer.close()
            except (ConnectionError, RuntimeError):
                pass
            if args.record:
                save_stereo(args.record, bytes(sent), bytes(player.played))


def save_stereo(path: str, left: bytes, right: bytes) -> None:
    import wave
    a = np.frombuffer(left, dtype=np.int16)
    b = np.frombuffer(right, dtype=np.int16)
    n = max(a.size, b.size)
    st = np.zeros((n, 2), dtype=np.int16)
    st[:a.size, 0], st[:b.size, 1] = a, b
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(st.tobytes())
    print(f"💾 Бичлэг: {path} ({n / RATE:.0f} сек)")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n📴 Дуудлагыг таслав.")
