"""Ярианы тархи: Claude, стриминг горимоор + хэрэгслүүд (tool use)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import AsyncIterator, Union

from anthropic import AsyncAnthropic, BadRequestError

from .config import Settings
from .kb import HelpCenter, format_context

log = logging.getLogger("llm")

TOOLS = [
    {
        "name": "transfer_to_human",
        "description": (
            "Дуудлагыг хүн оператор руу шилжүүлнэ. Харилцагч хүнтэй ярих хүсэлт гаргасан, "
            "гомдол/маргаантай асуудал, эсвэл мэдлэгийн санд хариулт байхгүй үед ашигла. "
            "Дуудахаасаа өмнө 'Таныг ажилтан руу холбож байна' гэх мэтээр хэлсэн байх ёстой."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string", "description": "Шилжүүлэх шалтгаан, товч"}},
            "required": ["reason"],
        },
    },
    {
        "name": "end_call",
        "description": (
            "Харилцагч баяртай гэж хэлсэн эсвэл асуудал бүрэн шийдэгдсэн үед дуудлагыг дуусгана. "
            "Дуудахаасаа өмнө эелдгээр баяртай гэж хэлсэн байх ёстой."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"summary": {"type": "string", "description": "Дуудлагын товч хураангуй"}},
            "required": ["summary"],
        },
    },
]


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


Event = Union[str, ToolCall]


def build_system_prompt(cfg: Settings) -> str:
    base = cfg.prompt_file.read_text(encoding="utf-8")
    knowledge = []
    if cfg.knowledge_dir.exists():
        for p in sorted(cfg.knowledge_dir.glob("*.md")):
            text = re.sub(r"<!--.*?-->", "", p.read_text(encoding="utf-8"), flags=re.S).strip()
            knowledge.append(f"## {p.stem}\n{text}")
    return (
        base.replace("{OPERATOR_NAME}", cfg.operator_name)
        .replace("{COMPANY_NAME}", cfg.company_name)
        .replace("{KNOWLEDGE}", "\n\n".join(knowledge) or "(мэдлэгийн сан хоосон)")
    )


class Brain:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.client = AsyncAnthropic(api_key=cfg.anthropic_api_key)
        self.system = build_system_prompt(cfg)
        self.kb = HelpCenter.load(cfg.knowledge_dir / "help_center.json")

    def system_blocks(self, messages: list[dict]) -> list[dict]:
        """Кэшлэгдсэн үндсэн промпт + энэ ээлжийн асуултад хамаатай заавар (кэшийн араас)."""
        blocks = [{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}]
        if self.kb:
            users = [m["content"] for m in messages if m["role"] == "user"]
            # Сүүлийн хоёр асуулт — "тэгээд дараа нь яах вэ?" гэх мэт үргэлжлэлд өмнөх сэдэв хэрэгтэй
            found = self.kb.search(" ".join(users[-2:]))
            if found:
                blocks.append({"type": "text", "text": (
                    "# ХОЛБОГДОХ ЗААВАР (help.magicfinance.mn-ээс энэ асуултад хайж олсон)\n"
                    "Асуултад хамаатай бол эндээс хариул. Хамааралгүй бол үл тоо.\n\n"
                    + format_context(found))})
        return blocks

    # Haiku 5.5 анхнаасаа бодож (adaptive thinking) хариулдаг — эхний үг 2.5–4с болдог.
    # Утасны ярианд хурд хэрэгтэй тул бодолтыг унтраана. Sonnet 5.5 зэрэг зарим загвар
    # "disabled"-ийг хүлээж авдаггүй, оронд нь "between_tools" шаарддаг — алдаанаас нь танина.
    _thinking: dict[str, dict] = {}   # загвар → thinking параметр

    async def respond(self, messages: list[dict]) -> AsyncIterator[Event]:
        """Текстийн хэсгүүд (str), дараа нь шаардлагатай бол ToolCall-ууд гаргана."""
        try:
            stream_cm = self.client.messages.stream(
                model=self.cfg.llm_model,
                max_tokens=self.cfg.llm_max_tokens,
                # Системийн промптыг кэшлэвэл дуудлага бүрт хурдан, хямд болно
                system=self.system_blocks(messages),
                thinking=self._thinking.get(self.cfg.llm_model, {"type": "disabled"}),
                messages=messages,
                tools=TOOLS,
            )
            stream = await stream_cm.__aenter__()
        except BadRequestError as e:
            if "between_tools" not in str(e) or self.cfg.llm_model in self._thinking:
                raise
            log.info("%s: бодолтыг унтраахдаа between_tools ашиглана", self.cfg.llm_model)
            Brain._thinking[self.cfg.llm_model] = {"type": "between_tools"}
            async for ev in self.respond(messages):
                yield ev
            return
        try:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
        finally:
            await stream_cm.__aexit__(None, None, None)
        for block in final.content:
            if block.type == "tool_use":
                yield ToolCall(block.id, block.name, dict(block.input))
