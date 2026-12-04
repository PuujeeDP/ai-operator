"""API түлхүүргүйгээр ажиллах тестүүд: протокол, хуваагч, тоглуулагч, бүтэн дуудлагын урсгал."""
import asyncio
import dataclasses
import time
import uuid

import pytest

from voiceop import call_session as cs
from voiceop.audiosocket import (
    FRAME_BYTES, KIND_AUDIO, KIND_HANGUP, KIND_UUID, AudioPlayer, encode_frame, read_frame,
)
from voiceop.config import settings
from voiceop.llm import ToolCall
from voiceop.text_chunker import SentenceChunker, clean


# ---------------------------------------------------------------- protocol
def test_frame_roundtrip():
    async def go():
        r = asyncio.StreamReader()
        u = uuid.uuid4()
        r.feed_data(encode_frame(KIND_UUID, u.bytes) + encode_frame(KIND_AUDIO, b"\x01" * 320)
                    + encode_frame(KIND_HANGUP))
        f1, f2, f3 = [await read_frame(r) for _ in range(3)]
        assert f1.uuid == str(u)
        assert (f2.kind, len(f2.payload)) == (KIND_AUDIO, 320)
        assert (f3.kind, f3.payload) == (KIND_HANGUP, b"")
    asyncio.run(go())


# ---------------------------------------------------------------- chunker
def test_chunker_sentences_and_early_first_chunk():
    c = SentenceChunker()
    out = []
    for tok in ["За, ", "ойлголоо. ", "Манай ажлын цаг ", "есөн цагаас эхэлнэ. ", "Өөр асуух"]:
        out += c.push(tok)
    out += c.flush()
    assert out == ["За, ойлголоо.", "Манай ажлын цаг есөн цагаас эхэлнэ.", "Өөр асуух"]


def test_chunker_comma_split_for_long_first_chunk():
    c = SentenceChunker(first_min=20)
    out = c.push("Тийм ээ, манай салбар Сүхбаатар дүүрэгт, ")
    assert out and out[0].endswith(",")


def test_clean_markdown():
    assert clean("**Сайн** байна уу\n- нэг") == "Сайн байна уу нэг"


# ---------------------------------------------------------------- player
def test_player_paces_and_clears():
    async def go():
        sent = []
        p = AudioPlayer(sent.append)
        p.start()
        done = []
        p.play(b"\x01" * FRAME_BYTES * 10, on_done=lambda: done.append(1))
        t = time.monotonic()
        await p.wait_idle()
        el = time.monotonic() - t
        assert len(sent) == 10 and done == [1]
        assert 0.15 < el < 0.4, el          # 10 × 20мс ≈ 0.2 сек
        p.play(b"\x01" * FRAME_BYTES * 100)
        await asyncio.sleep(0.1)
        p.clear()                           # barge-in
        await asyncio.sleep(0.1)
        assert len(sent) < 25 and not p.is_playing
        await p.stop()
    asyncio.run(go())


def test_player_filler_goes_before_pending_segment():
    async def go():
        sent = []
        p = AudioPlayer(sent.append)
        p.start()
        seg = p.open_segment()               # TTS хүлээж буй өгүүлбэр
        p.play(b"\x07" * FRAME_BYTES, front=True)
        await asyncio.sleep(0.06)
        assert sent and sent[0][3:4] == b"\x07"
        seg.feed(b"\x02" * FRAME_BYTES)
        seg.close()
        p.poke()
        await p.wait_idle()
        assert sent[-1][3:4] == b"\x02"
        await p.stop()
    asyncio.run(go())


# ------------------------------------------------------- full call flow
class FakeSTT:
    inst = None

    def __init__(self, cfg, http, on_partial, on_final):
        self.on_partial, self.on_final = on_partial, on_final
        self.bytes = 0
        FakeSTT.inst = self

    async def connect(self): pass
    async def send_audio(self, pcm): self.bytes += len(pcm)
    async def close(self): pass


class FakeTTS:
    async def stream(self, text, previous_text=""):
        for _ in range(5):  # өгүүлбэр бүр 5 × 20мс
            await asyncio.sleep(0.005)
            yield b"\x05" * FRAME_BYTES


class FakeCache:
    async def get(self, text): return b"\x09" * FRAME_BYTES * 3


class FakeBrain:
    def __init__(self, script): self.script, self.calls = script, []

    async def respond(self, messages):
        self.calls.append([dict(m) for m in messages])
        for ev in self.script.pop(0):
            await asyncio.sleep(0.01)
            yield ev


def run_call(script, scenario, tmp_path):
    async def go():
        cfg = dataclasses.replace(settings, transcripts_dir=tmp_path, idle_reprompt=60, filler_after=5)
        cs.ScribeRealtimeSTT = FakeSTT
        brain = FakeBrain(script)
        routes = {}
        result = {}

        async def handle(r, w):
            s = cs.CallSession(cfg, r, w, None, brain, FakeTTS(), FakeCache(), routes)
            result["s"] = s
            await s.run()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        r, w = await asyncio.open_connection("127.0.0.1", port)
        call_id = uuid.uuid4()
        w.write(encode_frame(KIND_UUID, call_id.bytes))
        got = {"audio": 0, "hangup": False}

        async def recv():
            try:
                while True:
                    f = await read_frame(r)
                    if f.kind == KIND_AUDIO: got["audio"] += 1
                    if f.kind == KIND_HANGUP:
                        got["hangup"] = True
                        return
            except asyncio.IncompleteReadError:
                return

        rx = asyncio.create_task(recv())
        await asyncio.sleep(0.15)
        await scenario(result["s"], w)
        await asyncio.wait_for(rx, 5)
        w.close()
        server.close()
        return result["s"], brain, routes, got, str(call_id)
    return asyncio.run(go())


def test_full_call_answer_then_transfer(tmp_path):
    script = [
        ["За, ойлголоо. ", "Манай ажлын цаг есөн цагаас эхэлнэ."],
        ["Таныг ажилтан руу холбож байна.", ToolCall("t1", "transfer_to_human", {"reason": "гомдол"})],
    ]

    async def scenario(s, w):
        w.write(encode_frame(KIND_AUDIO, b"\0" * FRAME_BYTES))
        await asyncio.sleep(0.05)
        await FakeSTT.inst.on_final("Ажлын цаг хэд вэ?")
        await asyncio.sleep(0.6)
        await FakeSTT.inst.on_final("Хүнтэй ярья")

    s, brain, routes, got, cid = run_call(script, scenario, tmp_path)
    assert got["hangup"] and routes[cid] == "transfer"
    assert FakeSTT.inst.bytes == FRAME_BYTES
    roles = [m["role"] for m in s.messages]
    assert roles == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert "есөн цагаас" in s.messages[3]["content"]
    assert (tmp_path / f"{cid}.jsonl").exists()


def test_barge_in_records_only_heard_part(tmp_path):
    long_answer = [f"Өгүүлбэр {i}. " for i in range(10)]
    script = [long_answer, ["За, хэлээрэй.", ToolCall("t", "end_call", {"summary": "x"})]]

    async def scenario(s, w):
        await FakeSTT.inst.on_final("Хүргэлтийн талаар")
        await asyncio.sleep(0.35)                  # хэдхэн өгүүлбэр л тоглогдоно
        await FakeSTT.inst.on_partial("за")        # backchannel — таслахгүй
        assert s.player.is_playing
        await FakeSTT.inst.on_partial("Үгүй ээ, хүлээ")
        assert not s.player.is_playing             # barge-in
        await FakeSTT.inst.on_final("Үгүй ээ, хүлээ")

    s, brain, routes, got, cid = run_call(script, scenario, tmp_path)
    interrupted = s.messages[3]["content"]
    assert "харилцагч яриаг таслав" in interrupted
    assert "Өгүүлбэр 9" not in interrupted
    assert routes[cid] == "hangup" and got["hangup"]
    # Хоёр дахь хүсэлтэд Claude тасалдсан хариултыг харсан байх ёстой
    assert "таслав" in brain.calls[1][-2]["content"]


def test_backchannel_detection():
    assert cs.is_backchannel("За.")
    assert cs.is_backchannel("Тийм ээ")
    assert not cs.is_backchannel("Захиалга")


def test_speculative_reply_reused_when_final_matches_partial(tmp_path):
    script = [["Бямба гарагт ажилладаг.", ToolCall("t", "end_call", {"summary": "x"})]]

    async def scenario(s, w):
        await FakeSTT.inst.on_partial("бямба гарагт ажилладаг уу")
        await asyncio.sleep(0.3)                    # урьдчилсан хариулт эхэлсэн
        assert s.spec is not None and len(brain_calls(s)) == 1
        await FakeSTT.inst.on_final("Бямба гарагт ажилладаг уу?")  # цэг таслал өөр ч утга ижил

    s, brain, routes, got, cid = run_call(script, scenario, tmp_path)
    assert len(brain.calls) == 1                    # Claude-ыг дахин дуудаагүй
    assert brain.calls[0][-1]["content"] == "бямба гарагт ажилладаг уу"
    assert s.messages[-2] == {"role": "user", "content": "Бямба гарагт ажилладаг уу?"}
    assert "Бямба гарагт ажилладаг." in s.messages[-1]["content"]
    assert routes[cid] == "hangup"


def test_speculative_reply_dropped_when_final_differs(tmp_path):
    script = [["Буруу хариулт."], ["Зөв хариулт.", ToolCall("t", "end_call", {"summary": "x"})]]

    async def scenario(s, w):
        await FakeSTT.inst.on_partial("үнэ төлбөртэй юу")
        await asyncio.sleep(0.3)
        await FakeSTT.inst.on_final("Хаана байрладаг вэ?")

    s, brain, routes, got, cid = run_call(script, scenario, tmp_path)
    assert len(brain.calls) == 2
    assert brain.calls[1][-1]["content"] == "Хаана байрладаг вэ?"
    assert "Зөв хариулт." in s.messages[-1]["content"]
    assert "Буруу" not in " ".join(m["content"] for m in s.messages)


def brain_calls(s):
    return s.brain.calls


def test_same_question_tolerates_stt_revisions_but_not_negation():
    n = cs.norm_text
    assert cs.same_question(n("Танай дэлгүүр хаана байрлаж байна"), n("Танай дэлгүүр хаана байрладаг вэ?"), 0.8)
    assert not cs.same_question(n("Танай дэлгүүр үнэ төлбөртэй юм уу"), n("Танай дэлгүүр хаана байрлалтай вэ"), 0.8)
    assert not cs.same_question(n("захиалгаа цуцалмаар байна"), n("захиалгаа цуцлахгүй байна"), 0.5)
    assert not cs.same_question(n("хүргэлт үнэтэй юу"), n("хүргэлт үнэгүй юу"), 0.5)
    assert not cs.same_question(n("сайн байна уу"), n("сайн байна уу та нар бямба гарагт ажилладаг уу"), 0.8)
    assert not cs.same_question(n("хаана байрлаж байна"), n("хаана байрладаг вэ"), 1.0)
    # STT завсрын текстийн төгсгөлд утгагүй үг нэмсэн — эхлэл ижил ч өөр гэж үзнэ
    assert not cs.same_question(
        n("сайн байна уу би кодны хүсэлт хэлгээгээ төлбөрөө төлсөн гэтэл код нь үгүй байна тэгэхээр т"),
        n("Сайн байна уу? Би кодны хүсэлт хэлгээгээ төлбөрөө төлсөн, гэтэл код ирэхгүй байна."), 0.8)


def test_clean_strips_xml_tags():
    assert clean("За <thinking>дотоод</thinking>ойлголоо") == "За дотоодойлголоо"


def test_tts_stall_is_cut_and_retried_only_before_audio():
    from aiohttp import web
    import aiohttp
    from voiceop.tts import ElevenLabsTTS

    async def go():
        calls = {"n": 0}

        async def handler(req):
            calls["n"] += 1
            resp = web.StreamResponse()
            await resp.prepare(req)
            if calls["n"] == 1:
                await asyncio.sleep(1)           # 1-р оролдлого: юу ч өгөхгүй гацна → дахин оролдоно
            else:
                await resp.write(b"\x01\x00" * 80)
                await asyncio.sleep(1)           # 2-р оролдлого: дуу эхлээд гацна → зогсоно
            return resp

        app = web.Application()
        app.router.add_post("/v1/text-to-speech/{v}/stream", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        async with aiohttp.ClientSession() as http:
            tts = ElevenLabsTTS(settings, http)
            tts.BASE_URL, tts.READ_TIMEOUT = f"http://127.0.0.1:{port}", 0.2
            got = [pcm async for pcm in tts.stream("сайн уу")]
        await runner.cleanup()
        return calls["n"], b"".join(got)

    n, audio = asyncio.run(go())
    assert n == 2 and len(audio) == 160


def test_numbers_verbalized_for_tts():
    from voiceop.numbers import verbalize
    assert verbalize("Утас 7712-6060.") == "Утас далан долоо, арван хоёр, жаран, жаран."
    assert verbalize("88113225") == "наян найм, арван нэг, гучин хоёр, хорин тав"
    assert verbalize("утас 9905 1020") == "утас ерэн ес, тэг тав, арван, хорин"
    assert verbalize("Данс 5926008106") == "Данс тавин ес, хорин зургаа, тэг тэг, наян нэг, тэг зургаа"
    assert verbalize("1234567") == "арван хоёр, гучин дөрөв, тавин зургаа, долоо"
    assert verbalize("Мэжик Клоуд ХХК-ийн данс, Мэжик Клоуд ХХК") == "Мэжик Клоуд компанийн данс, Мэжик Клоуд компани"
    assert verbalize("ХХК-д, ХХК-тай, ХХКийг") == "компанид, компанитай, компанийг"
    assert verbalize("500,000₮ ба 2024 он") == "500,000₮ ба 2024 он"   # үнэ, он хөндөгдөхгүй
    assert verbalize("НӨАТ-ын тайлан, НӨТ төлөгч, НӨАТ-д") == "Нөөтийн тайлан, нөөт төлөгч, нөөтөд"
    assert verbalize("НӨАТ-ын тайлан. \"НӨАТ\" гэж") == "Нөөтийн тайлан. \"Нөөт\" гэж"
    assert verbalize("ХХОАТ, ААНОАТ-ын") == "ХХОАТ, ААНОАТ-ын"   # бусад татвар хөндөгдөхгүй
    assert verbalize("www.magicgroup.mn сайт") == "мэжикгрүп цэг эм эн сайт"
    assert verbalize("Вэ вэ вэ цэг мэжикгрүп цэг эм эн руу") == "Мэжикгрүп цэг эм эн руу"
    assert verbalize("сайт нь вэ вэ вэ цэг мэжикгрүп") == "сайт нь мэжикгрүп"


def test_no_sain_yavaarai_goodbye():
    from voiceop.text_chunker import clean
    assert clean("Баярлалаа, баяртай! Сайн яваарай.") == "Баярлалаа, баяртай!"
    assert clean("Баярлалаа, баяртай, сайн яваарай!") == "Баярлалаа, баяртай!"
    assert clean("Манай утас: 7712-6060.") == "Манай утас: далан долоо, арван хоёр, жаран, жаран."


def test_contact_placeholders_spoken():
    assert clean("Манай утас [[УТАС]], данс [[ДАНС]].") == (
        "Манай утас далан долоо, арван хоёр, жаран, жаран, "
        "данс тавин ес, хорин зургаа, тэг тэг, наян нэг, тэг зургаа.")


def test_mixed_script_words_transliterated():
    from voiceop.text_chunker import fix_mixed_script
    assert fix_mixed_script("тоотод байрladag.") == "тоотод байрладаг."
    assert fix_mixed_script("Magic Finance програм, Office 2019") == "Magic Finance програм, Office 2019"


def test_stale_partial_after_commit_ignored():
    from voiceop.stt import is_stale_partial
    last = "Танай оффис хаана байрладаг вэ?"
    assert is_stale_partial("Танай", last)
    assert is_stale_partial("Танай офис хаана б", last)   # бичлэг зөрсөн ч хуучин
    assert is_stale_partial("танай оффис хаана байрладаг вэ", last)
    assert not is_stale_partial("Дансны дугаар", last)
    assert not is_stale_partial("Танай оффис хаана байрладаг вэ? Бас утас", last)
    assert not is_stale_partial("Танай", "")
