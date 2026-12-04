"""Тусламжийн сангаас (help.magicfinance.mn) асуултад хамаатай зааврыг хайна.

305 нийтлэлийг бүгдийг промптод хийвэл ~150К токен болж хариулт удаашрах тул
ээлж бүрт локал BM25 хайлтаар хамгийн хамаатай хэдийг нь л Claude-д өгнө.
Хайлт ~1мс, гадны сервис шаардахгүй.

Монгол хэл нөхцөл залгадаг ("тайлан", "тайланг", "тайлангаа") тул үгийг
эхний STEM үсгээр нь харьцуулна.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("kb")

STEM = 5
TITLE_WEIGHT = 3
_WORD = re.compile(r"[0-9a-zа-яёөү]+")
STOP = {
    "вэ", "бэ", "уу", "үү", "юу", "юү", "яаж", "хэрхэн", "ямар", "би", "та", "миний", "манай",
    "энэ", "тэр", "нь", "бол", "болон", "ба", "гэж", "гэх", "байна", "байгаа", "байдаг",
    "хийх", "хийдэг", "дээр", "руу", "рүү", "тэгээд", "одоо", "сайн", "за", "тийм", "мөн",
    "програм", "программ", "програмын", "программын", "зураг",
}


def tokens(text: str) -> list[str]:
    return [w[:STEM] for w in _WORD.findall(text.lower()) if len(w) > 1 and w not in STOP]


@dataclass
class Article:
    id: int
    title: str
    category: str
    text: str


class HelpCenter:
    def __init__(self, articles: list[Article], k1: float = 1.4, b: float = 0.75):
        self.articles = articles
        self.k1, self.b = k1, b
        self.tf: list[Counter] = []
        for a in articles:
            c = Counter(tokens(a.text))
            for t in tokens(a.title + " " + a.category):
                c[t] += TITLE_WEIGHT
            self.tf.append(c)
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(t for c in self.tf for t in c)
        n = len(articles)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def load(cls, path: Path) -> "HelpCenter | None":
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        arts = [Article(a["id"], a["title"], a.get("category", ""), a["text"]) for a in raw]
        log.info("Тусламжийн сан: %d нийтлэл", len(arts))
        return cls(arts)

    def search(self, query: str, k: int = 3, min_score: float = 4.0) -> list[Article]:
        q = set(tokens(query))
        if not q:
            return []
        scored = []
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
            if s >= min_score:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [self.articles[i] for _, i in scored[:k]]


def format_context(articles: list[Article], max_chars: int = 1500) -> str:
    """Claude-д өгөх хэлбэр: нийтлэл бүрийн эхний хэсэг (утсаар урт заавар уншихгүй)."""
    parts = []
    for a in articles:
        body = a.text.replace("[зураг]", "").strip()
        if len(body) > max_chars:
            body = body[:max_chars].rsplit(" ", 1)[0] + " …(үргэлжлэл нь сайтад)"
        parts.append(f"### {a.title}  [{a.category}]\n{body}")
    return "\n\n".join(parts)
