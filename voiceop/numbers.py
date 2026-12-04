"""Утас, дансны дугаарыг дуудах үг болгоно (TTS-ийн өмнө).

Claude дугаарыг үгээр бичихдээ алддаг ("далан долоо" → "долоон зуун"), харин
цифрийг найдвартай хуулдаг. Тиймээс Claude цифрээр бичээд, энд кодоор хөрвүүлнэ
(утас, данс аль аль нь хоёр хоёр цифрээр):
  7712-6060   → "далан долоо, арван хоёр, жаран, жаран"
  5926008106  → "тавин ес, хорин зургаа, тэг тэг, наян нэг, тэг зургаа"
"""
from __future__ import annotations

import re

DIGITS = ["тэг", "нэг", "хоёр", "гурав", "дөрөв", "тав", "зургаа", "долоо", "найм", "ес"]
# Утасны дугаар уншихад хэрэглэдэг хэлбэр (жаран, далан …)
TENS = ["", "арван", "хорин", "гучин", "дөчин", "тавин", "жаран", "далан", "наян", "ерэн"]

# Өгүүлбэрийн төгсгөлийн цэгийг зөвшөөрнө, харин 500,000 эсвэл 1.5 шиг тооны хэсэг бол хөндөхгүй
_PHONE = re.compile(r"(?<!\d)(?<!\d[.,])(\d{4})[- ]?(\d{4})(?!\d|[.,]\d)")
_LONG = re.compile(r"(?<!\d)(?<!\d[.,])\d{6,}(?!\d|[.,]\d)")


def pair(two: str) -> str:
    if len(two) == 1:
        return DIGITS[int(two)]
    t, u = int(two[0]), int(two[1])
    if t == 0:
        return f"тэг {DIGITS[u]}"
    return TENS[t] if u == 0 else f"{TENS[t]} {DIGITS[u]}"


def pairs(digits: str) -> str:
    """Хоёр хоёроор: 5926008106 → "тавин ес, хорин зургаа, тэг тэг, наян нэг, тэг зургаа"."""
    return ", ".join(pair(digits[i:i + 2]) for i in range(0, len(digits), 2))


# Мэдлэгийн санд дугаарын оронд эдгээр тэмдэглэгээ байна. Claude тоо харахгүй тул үгээр
# бичих гэж оролдохгүй, зөвхөн тэмдэглэгээг хуулна; энд зөв дуудлагаар орлуулна.
# Дугаар өөрчлөгдвөл ЭНД л засна.
NUMBERS = {
    "[[УТАС]]": "77126060",
    "[[ДАНС]]": "5926008106",
}

# "ХХК" гэж уншуулахгүй — "компани" гэж хэлнэ (нөхцөлийг нь дагуулна)
_LLC = re.compile(r"ХХК(?:-?(ийн|ийг|ыг|ын|д|т|тай|аас|ээс|руу|рүү))?")
_LLC_SUFFIX = {"ийн": "йн", "ын": "йн", "ийг": "йг", "ыг": "йг", "аас": "аас", "ээс": "аас"}


def _llc(m: re.Match) -> str:
    suf = m.group(1) or ""
    return "компани" + _LLC_SUFFIX.get(suf, suf)


# "НӨАТ" (Claude заримдаа "НӨТ" гэж бичдэг) → "нөөт", нөхцөлийг нь дагуулна
_VAT = re.compile(
    r"(?<![А-ЯЁӨҮа-яёөү])НӨА?Т(?:-?(ийн|ын|ийг|ыг|ад|эд|д|т|тай|тэй|аас|ээс|руу|рүү))?(?![А-ЯЁӨҮа-яёөү])"
)
_VAT_SUFFIX = {"ийн": "ийн", "ын": "ийн", "ийг": "ийг", "ыг": "ийг", "ад": "өд", "эд": "өд", "д": "өд",
               "т": "өд", "тай": "тэй", "тэй": "тэй", "аас": "өөс", "ээс": "өөс", "руу": " рүү", "рүү": " рүү"}


def _vat(m: re.Match) -> str:
    word = "нөөт" + _VAT_SUFFIX.get(m.group(1) or "", "")
    before = m.string[:m.start()].rstrip(" \"'«“")
    return word.capitalize() if not before or before[-1] in ".!?" else word


# Вэб хаягийг "вэ вэ вэ"-гүйгээр, шууд "мэжикгрүп цэг эм эн" гэж хэлнэ
_SITES = [
    (re.compile(r"(?:https?://)?(?:www\.)?magicgroup\.mn", re.I), "мэжикгрүп цэг эм эн"),
    (re.compile(r"(?:https?://)?help\.magicfinance\.mn", re.I), "хэлп цэг мэжикфайнанс цэг эм эн"),
]
_WWW = re.compile(r"(?<![А-ЯЁӨҮа-яёөү])вэ,? вэ,? вэ,? цэг (\w)", re.I)


def verbalize(text: str) -> str:
    for key, digits in NUMBERS.items():
        text = text.replace(key, pairs(digits))
    text = _LLC.sub(_llc, text)
    text = _VAT.sub(_vat, text)
    for rx, spoken in _SITES:
        text = rx.sub(spoken, text)
    # өгүүлбэрийн эхэнд байсан бол дараагийн үсгийг томруулна
    text = _WWW.sub(lambda m: m.group(1).upper() if m.group(0)[0].isupper() else m.group(1), text)
    text = _PHONE.sub(lambda m: pairs(m.group(1) + m.group(2)), text)
    return _LONG.sub(lambda m: pairs(m.group(0)), text)
