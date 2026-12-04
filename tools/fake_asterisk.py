"""Утас, Asterisk-гүйгээр турших хэрэгсэл.

Жинхэнэ Asterisk шиг AudioSocket-оор холбогдож, таны WAV бичлэгийг
"харилцагчийн яриа" болгон илгээгээд, AI-ийн хариултыг WAV болгон хадгална.

Бичлэгээ 8кГц mono болгох:
    ffmpeg -i minii_asuult.m4a -ar 8000 -ac 1 -sample_fmt s16 question.wav

Ажиллуулах:
    python tools/fake_asterisk.py question.wav --out reply.wav

Бүтэн ярианы бичлэг (харилцагч + бот, бодит цаг хугацаагаар) хийх:
    python tools/fake_asterisk.py q1.wav q2.wav --record call.wav

--reply-wait нь дээд хязгаар: бот ярьж дуусаад --gap секунд чимээгүй болмогц
дараагийн асуултыг илгээнэ (жинхэнэ харилцагч шиг).
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
import uuid
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voiceop.audiosocket import (  # noqa: E402
    FRAME_BYTES, KIND_AUDIO, KIND_HANGUP, KIND_UUID, encode_frame, read_frame,
)

SILENCE = b"\x00" * FRAME_BYTES


def load_wav(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (8000, 1, 2):
            raise SystemExit("WAV нь 8000Hz, mono, 16-bit байх ёстой (ffmpeg зааврыг үзнэ үү)")
        return w.readframes(w.getnframes())


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="*", help="Харилцагчийн ярианы WAV (дарааллаар)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9092)
    ap.add_argument("--out", default="reply.wav")
    ap.add_argument("--greet-wait", type=float, default=6.0, help="Мэндчилгээг сонсох хугацаа")
    ap.add_argument("--reply-wait", type=float, default=10.0, help="Хариулт хүлээх дээд хугацаа")
    ap.add_argument("--gap", type=float, default=1.0,
                    help="Бот ярьж дуусаад ийм удаан чимээгүй болмогц дараагийн асуултыг хэлнэ")
    ap.add_argument("--record", help="Хоёр талын яриаг нэг WAV-д хольж бичих")
    args = ap.parse_args()

    reader, writer = await asyncio.open_connection(args.host, args.port)
    writer.write(encode_frame(KIND_UUID, uuid.uuid4().bytes))
    received = bytearray()
    done = asyncio.Event()
    waiting_since: list[float] = []   # харилцагч ярьж дууссан мөч
    latencies: list[float] = []
    t_start = time.monotonic()
    timeline: list[tuple[str, float, bytes]] = []   # (тал, секунд, PCM) — хоёр талын бичлэг
    last_rx = [0.0]                              # ботын сүүлийн дуут frame-ийн цаг

    async def recv() -> None:
        try:
            while True:
                f = await read_frame(reader)
                if f.kind == KIND_AUDIO:
                    received.extend(f.payload)
                    now = time.monotonic()
                    timeline.append(("bot", now - t_start, f.payload))
                    if any(f.payload):
                        last_rx[0] = now
                    if waiting_since and max(abs(int.from_bytes(f.payload[i:i + 2], "little", signed=True))
                                             for i in range(0, len(f.payload), 2)) > 500:
                        lat = time.monotonic() - waiting_since.pop()
                        latencies.append(lat)
                        print(f"   ⏱ ярьж дууссанаас бот дуугарах хүртэл: {lat * 1000:.0f}мс")
                elif f.kind == KIND_HANGUP:
                    print("AI утсаа таслав")
                    break
        except asyncio.IncompleteReadError:
            pass
        done.set()

    async def send_for(pcm: bytes) -> None:
        """Жинхэнэ утас шиг 20мс тутамд нэг frame илгээнэ."""
        t = time.monotonic()
        for i in range(0, len(pcm), FRAME_BYTES):
            if done.is_set():
                return
            frame = pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
            writer.write(encode_frame(KIND_AUDIO, frame))
            if any(frame):
                timeline.append(("caller", time.monotonic() - t_start, frame))
            t += 0.02
            await asyncio.sleep(max(0, t - time.monotonic()))

    rx = asyncio.create_task(recv())
    await send_for(SILENCE * int(args.greet_wait / 0.02))
    for path in args.wav:
        print(f"→ илгээж байна: {path}")
        await send_for(load_wav(path))
        asked = time.monotonic()
        waiting_since[:] = [asked]
        # Бот хариулж эхлээд, дараа нь --gap сек чимээгүй болтол (эсвэл дээд хязгаар хүртэл) хүлээнэ
        while not done.is_set() and time.monotonic() - asked < args.reply_wait:
            await send_for(SILENCE * 5)
            if last_rx[0] > asked and time.monotonic() - last_rx[0] >= args.gap:
                break
    if not done.is_set():
        writer.write(encode_frame(KIND_HANGUP))
        await writer.drain()
    writer.close()
    await asyncio.wait_for(rx, 5)

    with wave.open(args.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(received))
    print(f"AI-ийн хариулт хадгалагдлаа: {args.out} ({len(received) / 16000:.1f} сек)")
    if args.record:
        save_mix(args.record, timeline)


def save_mix(path: str, timeline: list[tuple[str, float, bytes]]) -> None:
    """Хоёр талын яриаг нэг mono WAV-д холино.

    TCP хэд хэдэн frame-ийг нэг дор хүргэдэг тул ирсэн цагаар нь байрлуулбал
    frame-ууд давхцаж шажигнана. Тиймээс тал бүрийн frame-ийг өмнөхийнх нь араас
    залгаж байрлуулна; 100мс-ээс урт жинхэнэ завсар гарвал ирсэн цагийг нь авна.
    """
    import array
    placed: list[tuple[int, bytes]] = []
    cursor: dict[str, float] = {}
    for who, t, pcm in timeline:
        cur = cursor.get(who, -1.0)
        at = cur if 0 <= t - cur < 0.1 or t < cur else t
        placed.append((int(round(at * 8000)), pcm))
        cursor[who] = at + len(pcm) / 16000
    end = max((start + len(pcm) // 2 for start, pcm in placed), default=0)
    mix = array.array("i", bytes(4 * (end + 1)))
    for start, pcm in placed:
        for k, v in enumerate(array.array("h", pcm)):
            mix[start + k] += v
    out = array.array("h", (max(-32768, min(32767, v)) for v in mix))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(out.tobytes())
    print(f"Бүтэн ярианы бичлэг: {path} ({end / 8000:.1f} сек)")

if __name__ == "__main__":
    asyncio.run(main())
