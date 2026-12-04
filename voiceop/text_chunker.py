"""LLM-ийн стриминг текстийг TTS-д өгөх хэсгүүдэд хуваана.

Анхны хэсгийг аль болох эрт гаргах нь хариултын хоцролтыг багасгаж,
хүнтэй ярьж буй мэт мэдрэмж өгдөг гол зүйл.
"""
from __future__ import annotations

import re

from .numbers import verbalize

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
        # Цэвэрлэгээний дараа хоосон болсон өгүүлбэрийг ("Сайн яваарай." гэх мэт) алгасаад үргэлжлүүлнэ
        while m := _SENTENCE_END.search(self.buf):
            end = m.end()
            piece, self.buf = self.buf[:end], self.buf[end:]
            piece = clean(piece)
            if piece:
                self.emitted += 1
                return piece
        # Эхний хэсэг: таслалаар эрт таслах (хоцролт багасгах)
        limit = self.first_min if self.emitted == 0 else self.soft_max
        if len(self.buf) >= limit:
            breaks = list(_SOFT_BREAK.finditer(self.buf))
            if breaks:
                end = breaks[-1].end()
                if end >= min(limit, 12):
                    piece, self.buf = self.buf[:end], self.buf[end:]
                    piece = clean(piece)
                    if piece:
                        self.emitted += 1
                        return piece
        return None


_LAT2CYR = {
    "sh": "ш", "ch": "ч", "ts": "ц", "kh": "х", "ya": "я", "yo": "ё", "yu": "ю", "ai": "ай",
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "э", "f": "ф", "g": "г", "h": "х", "i": "и",
    "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
    "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "х", "y": "й", "z": "з",
}
_LAT_RUN = re.compile(r"[a-z]+", re.I)
_MIXED = re.compile(r"\w*(?:[а-яёөү][a-z]|[a-z][а-яёөү])\w*", re.I)


def _translit(m: re.Match) -> str:
    s, out, i = m.group(0).lower(), [], 0
    while i < len(s):
        two = s[i:i + 2]
        if two in _LAT2CYR:
            out.append(_LAT2CYR[two]); i += 2
        else:
            out.append(_LAT2CYR.get(s[i], s[i])); i += 1
    return "".join(out)


def fix_mixed_script(text: str) -> str:
    """LLM хааяа "байрladag" гэж кирилл, латин холино — латин хэсгийг кирилл болгоно."""
    return _MIXED.sub(lambda m: _LAT_RUN.sub(_translit, m.group(0)), text)


# Компани "Сайн яваарай" гэж үдэхгүй — Claude нэмчихвэл хасна
_SAIN_YAVAARAI = re.compile(r"([,.!]?)\s*(?:Та\s+)?[Сс]айн\s+яваарай([.!]?)")


def _drop_sain_yavaarai(m: re.Match) -> str:
    before, after = m.group(1), m.group(2)
    return (after or ".") if before == "," else before


def clean(text: str) -> str:
    """Утсаар уншихад хэрэггүй markdown тэмдэгтүүдийг арилгана."""
    text = verbalize(text)  # утас, дансны дугаарыг дуудах үг болгоно ([[…]]-г арилгахаас өмнө)
    text = fix_mixed_script(text)
    text = _SAIN_YAVAARAI.sub(_drop_sain_yavaarai, text)
    text = re.sub(r"<[^>]*>", "", text)  # дотоод XML таг дуугаар уншигдахгүй
    text = re.sub(r"[*_#`>\[\]]", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()
