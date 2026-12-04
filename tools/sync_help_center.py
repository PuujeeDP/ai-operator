"""help.magicfinance.mn-ийн бүх нийтлэлийг татаж knowledge/help_center.json болгоно.

Сайт шинэ заавар нэмэх бүрт дахин ажиллуулаад серверээ дахин асаана:
    python tools/sync_help_center.py

Сайт нь Laravel + Inertia тул хуудас бүрийн өгөгдөл <div id="app" data-page="…">
JSON дотор ирдэг. Зургийг (утсаар хэрэггүй) хасаж зөвхөн текстийг хадгална.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://help.magicfinance.mn"
OUT = Path(__file__).resolve().parent.parent / "knowledge" / "help_center.json"


def page(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ai-operator-kb-sync"})
    body = urllib.request.urlopen(req, timeout=30).read().decode()
    m = re.search(r'data-page="([^"]*)"', body)
    if not m:
        raise ValueError(f"data-page олдсонгүй: {url}")
    return json.loads(html.unescape(m.group(1)))


def to_text(h: str) -> str:
    h = re.sub(r"<img[^>]*>", " [зураг] ", h)
    h = re.sub(r"<(br|/p|/li|/h\d|/tr|/div)[^>]*>", "\n", h, flags=re.I)
    h = re.sub(r"<li[^>]*>", "- ", h, flags=re.I)
    h = re.sub(r"<[^>]+>", " ", h)
    h = html.unescape(h)
    h = re.sub(r"[ \t\xa0]+", " ", h)
    return re.sub(r"\n\s*\n+", "\n", h).strip()


def main() -> None:
    items, n = [], 1
    while True:
        a = page(f"{BASE}/kb/all?page={n}")["props"]["articles"]
        items += a["data"]
        if not a["next_page_url"]:
            break
        n += 1
        time.sleep(0.2)
    print(f"Жагсаалт: {len(items)} нийтлэл", file=sys.stderr)

    articles = []
    for it in items:
        try:
            d = page(f"{BASE}/kb/faq.php?id={it['id']}")["props"]["article"]
        except Exception as e:  # нэг нийтлэл алдаатай байсан ч бусдыг нь авна
            print(f"  алдаа id={it['id']}: {e}", file=sys.stderr)
            continue
        articles.append({
            "id": it["id"],
            "title": re.sub(r"\s+", " ", d["title"]).strip(),
            "category": it["category_name"],
            "views": it["views"],
            "text": to_text(d.get("content") or ""),
        })
        time.sleep(0.15)

    OUT.write_text(json.dumps(articles, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Хадгаллаа: {OUT} ({len(articles)} нийтлэл)", file=sys.stderr)


if __name__ == "__main__":
    main()
