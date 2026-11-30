"""Test sentences and test pages for the synthetic test (handoff/合成測驗設計.md sections 3-4).

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/synth/make_pages.py

For each form of each pair in data/pairs.json, the first Academia Sinica corpus hit that holds
the form exactly once, not the other form, and 12-40 characters once cut at punctuation. The
items are shuffled and rendered in each font onto ruled pages the size of the R0 scans.
Writes data/sentences_raw.json (corpus answers, cached), data/pages/<font>/S_pNN.jpg and
data/gold.json (per page: text_only of the page, and each item's target, other form, class,
swap direction and start index in that text).
"""
import json
import random
import re
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r0"))
from score import text_only                                         # noqa: E402

DATA = HERE / "data"
FONTS = {"chenyu": HERE / "_ext" / "fonts" / "ChenYuluoyan-2.0-Thin-unhinted.ttf",
         "xiaolai": HERE / "_ext" / "fonts" / "Xiaolai-Regular.ttf"}
SEED, MIN_LEN, MAX_LEN = 20261130, 12, 40
W, H, MARGIN, SIZE, PITCH = 1580, 2044, 110, 56, 100                # R0 scans: 1580x2044 at 250 DPI
PUNCT = "，。；：！？、"


def corpus_snippets(word: str, cache: dict) -> list:
    """Keyword-in-context lines the Sinica online search shows for word (cached)."""
    if word not in cache:
        import requests
        s = requests.Session()
        s.post("https://asbc.iis.sinica.edu.tw/index2.asp", data=b"", timeout=30)
        time.sleep(1)
        r = s.post("https://asbc.iis.sinica.edu.tw/process.asp", timeout=60, data={
            "inputword": word.encode("cp950"), "selectAB": "", "inputpos": "", "selectFeature": ""})
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.content.decode("cp950", "replace")))
        cache[word] = [p.strip() for p in text.split("more") if f" {word} " in p]
        (DATA / "sentences_raw.json").write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache[word]


def sentence(word: str, other: str, snippets: list):
    """First snippet that, cut at punctuation, holds word once, not other, MIN_LEN-MAX_LEN long."""
    for sn in snippets:
        left, _, right = sn.partition(f" {word} ")
        left, right = left.replace(" ", ""), right.replace(" ", "")
        i = max(left.rfind(p) for p in PUNCT)            # start after the last break before the word
        j = min((right.find(p) for p in PUNCT if p in right), default=-1)
        if i < 0 or j < 0:
            continue
        s = left[i + 1:] + word + right[:j + 1]
        if s.count(word) == 1 and other not in s and MIN_LEN <= len(text_only(s)) <= MAX_LEN:
            return s
    return None


def render(items: list, font_path: Path, out_dir: Path, rng: random.Random) -> list:
    """Lay the items out line by line, wrapping, a new line per item; one page per sheet."""
    font = ImageFont.truetype(str(font_path), SIZE)
    per_line = (W - 2 * MARGIN) // SIZE
    lines_per_page = (H - 2 * MARGIN) // PITCH
    pages, page, used = [], [], 0
    for it in items:
        n = -(-len(it["sentence"]) // per_line)
        if used + n > lines_per_page:
            pages.append(page)
            page, used = [], 0
        page.append(it)
        used += n
    pages.append(page)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold = []
    for k, page in enumerate(pages, 1):
        img = Image.new("L", (W, H), 255)
        d = ImageDraw.Draw(img)
        for y in range(MARGIN + PITCH, H - MARGIN + 1, PITCH):
            d.line([(MARGIN // 2, y), (W - MARGIN // 2, y)], fill=215, width=2)
        row, text, meta = 0, "", []
        for it in page:
            s = it["sentence"]
            meta.append({**{k: it[k] for k in ("target", "other", "class", "direction", "pair")},
                         "start": len(text) + text_only(s[:s.index(it["target"])]).__len__()})
            text += text_only(s)
            for c in range(0, len(s), per_line):
                chunk = s[c:c + per_line]
                line = Image.new("L", (W, PITCH), 0)
                ImageDraw.Draw(line).text((MARGIN + rng.randint(-20, 20), PITCH - SIZE - 18), chunk, font=font, fill=255)
                line = line.rotate(rng.uniform(-1, 1), resample=Image.BICUBIC)
                img.paste(0, (0, MARGIN + row * PITCH), line)
                row += 1
        img = img.filter(ImageFilter.GaussianBlur(0.6)).convert("RGB")
        img.save(out_dir / f"S_p{k:02d}.jpg", quality=85)
        gold.append({"page": f"S_p{k:02d}", "text": text, "items": meta})
    return gold


def main():
    pairs = json.loads((DATA / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    raw_f = DATA / "sentences_raw.json"
    cache = json.loads(raw_f.read_text(encoding="utf-8")) if raw_f.is_file() else {}
    items, dropped = [], []
    for cls, ps in pairs.items():
        for p in ps:
            x, y = p["forms"]                         # M: Taiwan form, mainland form; F: high, low
            for t, o in ((x, y), (y, x)):
                s = sentence(t, o, corpus_snippets(t, cache))
                if s is None:
                    dropped.append(t)
                    continue
                direction = ({x: "往大陸", y: "往台灣"} if cls == "M" else {x: "往低頻", y: "往高頻"})[t]
                items.append({"pair": f"{x}/{y}", "class": cls, "target": t, "other": o,
                              "direction": direction, "sentence": s})
    random.Random(SEED).shuffle(items)
    gold = {}
    for name, path in FONTS.items():
        gold[name] = render(items, path, DATA / "pages" / name, random.Random(SEED))
    (DATA / "gold.json").write_text(json.dumps({"items": len(items), "dropped": dropped, "fonts": gold},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(items), "items,", len(dropped), "dropped:", "、".join(dropped))
    print({k: len(v) for k, v in gold.items()}, "pages per font")


if __name__ == "__main__":
    main()
