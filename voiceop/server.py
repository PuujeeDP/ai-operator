"""Үндсэн сервер.

  • TCP :9092 — Asterisk AudioSocket дуудлагууд
  • HTTP :8085 — /route/<uuid> (дуудлага дууссаны дараа Asterisk хаашаа явахыг асууна)
                 /health
"""
from __future__ import annotations

import asyncio
import logging
import signal

import aiohttp
from aiohttp import web

from .call_session import FILLERS, IDLE_GOODBYE, REPROMPT, CallSession
from .config import settings
from .llm import Brain
from .tts import AudioCache, ElevenLabsTTS

log = logging.getLogger("server")


def check_config() -> None:
    missing = [n for n, v in {
        "ANTHROPIC_API_KEY": settings.anthropic_api_key,
        "ELEVENLABS_API_KEY": settings.elevenlabs_api_key,
        "ELEVENLABS_VOICE_ID": settings.voice_id,
    }.items() if not v]
    if missing:
        raise SystemExit(f".env файлд дутуу тохиргоо: {', '.join(missing)}")


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)-6s %(message)s")
    check_config()

    http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))
    brain = Brain(settings)
    tts = ElevenLabsTTS(settings, http)
    cache = AudioCache(tts)
    routes: dict[str, str] = {}
    active: set[asyncio.Task] = set()

    # Байнга хэлэх үгсийг урьдчилан үүсгэнэ — эхний дуудлага ч хурдан
    log.info("Дуут кэш бэлдэж байна…")
    warm = [settings.greeting_text(), REPROMPT, IDLE_GOODBYE, *FILLERS]
    # ElevenLabs багцууд зэрэг хүсэлтийн хязгаартай (жишээ нь 3) — 2-оос илүүг зэрэг явуулахгүй
    limit = asyncio.Semaphore(2)

    async def warm_one(text: str) -> bool:
        async with limit:
            return bool(await cache.get(text))

    ok = await asyncio.gather(*(warm_one(t) for t in warm))
    if not all(ok):
        log.warning("Кэшийн %d/%d хэллэг үүссэнгүй — дуудлагын үед дахин оролдоно", ok.count(False), len(ok))
    log.info("Бэлэн.")

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        session = CallSession(settings, reader, writer, http, brain, tts, cache, routes)
        task = asyncio.current_task()
        active.add(task)
        try:
            await session.run()
        except Exception:
            log.exception("Дуудлагад алдаа гарлаа")
        finally:
            active.discard(task)

    server = await asyncio.start_server(handle, settings.audiosocket_host, settings.audiosocket_port)
    log.info("AudioSocket сонсож байна %s:%s", settings.audiosocket_host, settings.audiosocket_port)

    async def route(req: web.Request) -> web.Response:
        return web.Response(text=routes.pop(req.match_info["uuid"], "hangup"))

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"ok": True, "active_calls": len(active)})

    app = web.Application()
    app.add_routes([web.get("/route/{uuid}", route), web.get("/health", health)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", settings.http_port).start()

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    await stop.wait()

    log.info("Зогсож байна…")
    server.close()
    for t in list(active):
        t.cancel()
    await runner.cleanup()
    await http.close()


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    run()
