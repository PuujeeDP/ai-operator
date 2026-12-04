"""Тохиргоо — бүгд .env файлаас уншигдана."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv заавал биш
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # Сервер
    audiosocket_host: str = _env("AUDIOSOCKET_HOST", "0.0.0.0")
    audiosocket_port: int = int(_env("AUDIOSOCKET_PORT", "9092"))
    http_port: int = int(_env("HTTP_PORT", "8085"))

    # Claude (ярианы тархи)
    anthropic_api_key: str = _env("ANTHROPIC_API_KEY")
    llm_model: str = _env("LLM_MODEL", "claude-haiku-5-5")
    llm_max_tokens: int = int(_env("LLM_MAX_TOKENS", "600"))

    # ElevenLabs (сонсох + ярих)
    elevenlabs_api_key: str = _env("ELEVENLABS_API_KEY")
    voice_id: str = _env("ELEVENLABS_VOICE_ID")
    tts_model: str = _env("TTS_MODEL", "eleven_v4_turbo")
    tts_stability: float = _float("TTS_STABILITY", 0.45)
    tts_similarity: float = _float("TTS_SIMILARITY", 0.8)
    tts_style: float = _float("TTS_STYLE", 0.15)
    tts_speed: float = _float("TTS_SPEED", 1.0)
    stt_model: str = _env("STT_MODEL", "scribe_v3_live")
    language: str = _env("LANGUAGE", "mn")
    # Хэрэглэгч хэдэн секунд чимээгүй болоход ээлж дууссанд тооцох вэ
    end_of_turn_silence: float = _float("END_OF_TURN_SILENCE", 0.6)
    # Харилцагч ийм удаан (сек) зогсмогц хариултыг урьдчилан бэлдэж эхэлнэ. 0 = унтраах
    speculative_delay: float = _float("SPECULATIVE_DELAY", 0.1)
    # Завсрын ба эцсийн текст хэр төстэй бол урьдчилсан хариултыг ашиглах вэ (1 = яг ижил байх ёстой)
    speculative_match: float = _float("SPECULATIVE_MATCH", 0.8)

    # Оператор
    operator_name: str = _env("OPERATOR_NAME", "Сараа")
    company_name: str = _env("COMPANY_NAME", "Манай компани")
    greeting: str = _env(
        "GREETING",
        "Сайн байна уу, {company}-ийн лавлах. Намайг {name} гэдэг. Танд юугаар туслах вэ?",
    )
    filler_after: float = _float("FILLER_AFTER_SECONDS", 1.4)
    idle_reprompt: float = _float("IDLE_REPROMPT_SECONDS", 9.0)
    max_call_seconds: float = _float("MAX_CALL_SECONDS", 900)
    # Barge-in: хэрэглэгч бот ярьж байхад хэдэн тэмдэгт хэлбэл ботыг зогсоох вэ
    barge_in_min_chars: int = int(_env("BARGE_IN_MIN_CHARS", "4"))

    prompt_file: Path = ROOT / _env("PROMPT_FILE", "prompts/system_mn.md")
    knowledge_dir: Path = ROOT / _env("KNOWLEDGE_DIR", "knowledge")
    transcripts_dir: Path = ROOT / _env("TRANSCRIPTS_DIR", "transcripts")
    # Харилцагчийн дууг transcripts/<uuid>.wav болгон хадгалах (яриа танилтыг шинжлэх, тохируулах).
    # Анхдагчаар унтраалттай — бодит харилцагчийн яриаг бичихэд тэдний зөвшөөрөл шаардлагатай.
    record_calls: bool = _env("RECORD_CALLS", "0").lower() in ("1", "true", "yes")

    def greeting_text(self) -> str:
        return self.greeting.format(company=self.company_name, name=self.operator_name)


settings = Settings()
