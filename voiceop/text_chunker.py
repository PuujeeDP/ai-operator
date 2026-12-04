"""LLM-ийн стриминг текстийг TTS-д өгөх хэсгүүдэд хуваана.

Анхны хэсгийг аль болох эрт гаргах нь хариултын хоцролтыг багасгаж,
хүнтэй ярьж буй мэт мэдрэмж өгдөг гол зүйл.
"""
from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"([.!?…]+)(\s+|$)")
_SOFT_BREAK = re.compile(r"[,;:—–]\s")


class SentenceChunker:
    def __init__(self, first_min: int = 20, soft_max: int = 110):
        self.buf = ""
        self.first_min = first_min
        self.soft_max = soft_max
        self.emitted = 0

    def push(self, text: str) -> list[str]:
        self.buf += text
        out: list[str] = []
        while True:
            piece = self._take()
            if piece is None:
                break
            out.append(piece)
        return out

    def flush(self) -> list[str]:
        piece = clean(self.buf)
        self.buf = ""
        return [piece] if piece else []

    def _take(self) -> str | None:
        m = _SENTENCE_END.search(self.buf)
        if m:
            end = m.end()
            piece, self.buf = self.buf[:end], self.buf[end:]
            piece = clean(piece)
            if piece:
                self.emitted += 1
                return piece
            return None
        # Эхний хэсэг: таслалаар эрт таслах (хоцролт багасгах)
        limit = self.first_min if self.emitted == 0 else self.soft_max
        if len(self.buf) >= limit:
            breaks = list(_SOFT_BREAK.finditer(self.buf))
            if breaks:
                end = breaks[-1].end()
                if end >= min(limit, 12):
                    piece, self.buf = self.buf[:end], self.buf[end:]
                    self.emitted += 1
                    return clean(piece)
        return None


def clean(text: str) -> str:
    """Утсаар уншихад хэрэггүй markdown тэмдэгтүүдийг арилгана."""
    text = re.sub(r"<[^>]*>", "", text)  # дотоод XML таг дуугаар уншигдахгүй
    text = re.sub(r"[*_#`>\[\]]", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()
