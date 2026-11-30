"""Flag, re-read, vote: where Gemini and Qwen read a page differently, crop that spot, read the
crop again, and let a program majority vote pick the text.

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/r0/run_reread.py

1. Flag: align Gemini's whole-page reading (results/baseline) with Qwen's (results/qwen_out/t0)
   character by character; every span where they differ (<= 6 characters on either side) is a
   suspect. No gold transcript is used here.
2. Locate: Gemini is asked for the bounding box of the suspect with a few characters of
   Gemini's own context around it (box_2d, 0–1000).
3. Re-read: the box, padded and enlarged 3x, is read alone with a copy-exactly prompt.
4. Vote: Gemini's reading, Qwen's reading and the crop's reading of the suspect; a reading
   with 2 of 3 votes wins, otherwise Gemini's stays. The crop votes for whichever of the two
   readings it contains with its neighbours; if it contains neither, it abstains.
   No LLM decides between readings and no person does.

Writes results/reread/: crops/, calls.json (every locate and re-read answer), transcripts/
(Gemini's reading with the voted fixes, as text_only), decisions.md.
"""
import io
import json
import os
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "results" / "reread"
sys.path.insert(0, str(HERE))
from run_baseline import retry                                    # noqa: E402
from run_vote import PAGES                                        # noqa: E402
from score import edit_counts, gold_text_sections, model_body, text_only  # noqa: E402

MODEL, CTX, MAX_SPAN, PAD, SCALE = "gemini-3.1-flash-lite", 6, 6, 0.04, 3
LOCATE = ("在這張筆記圖片中，找出包含這段文字的那一行手寫字的位置：「{text}」。"
          "只回傳 JSON，格式為 {{\"box_2d\": [ymin, xmin, ymax, xmax]}}，座標是 0 到 1000 的整數。")
REREAD = "以繁體中文逐字抄寫這張圖片中的手寫文字，照圖上實際寫的字原樣輸出，不要修正、不要改字、不要補字，也不要加任何說明。"


def suspects(g: str, q: str) -> list:
    """(g_start, g_end, gemini text, qwen text) where the two readings differ."""
    return [(i1, i2, g[i1:i2], q[j1:j2]) for op, i1, i2, j1, j2 in
            SequenceMatcher(None, g, q, autojunk=False).get_opcodes()
            if op != "equal" and max(i2 - i1, j2 - j1) <= MAX_SPAN]


def crop_vote(crop: str, left: str, right: str, options: list):
    """The option the crop reads, judged by the option with its neighbours; None if neither."""
    for k in (2, 1):
        hits = [o for o in options if (left[-k:] + o + right[:k]) in crop]
        if len(hits) == 1:
            return hits[0]
    return None


def main():
    os.environ["HF_TOKEN"] = ""
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from app import rag_core
    from google.genai import types

    def ask(img: Image.Image, prompt: str) -> str:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=92)
        return retry(lambda: rag_core._vision_generate(
            [types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), types.Part.from_text(text=prompt)],
            {"temperature": 0, "top_p": 0.95, "top_k": 20}, model=MODEL).text or "", prompt[:10])

    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    (OUT / "transcripts").mkdir(exist_ok=True)
    calls_f = OUT / "calls.json"
    calls = json.loads(calls_f.read_text(encoding="utf-8")) if calls_f.is_file() else {}
    gold = gold_text_sections(HERE / "標準辨識稿.md")
    load = lambda f: text_only(model_body(f.read_text(encoding="utf-8")))
    log, tot = [], {"N": 0, "base": 0, "new": 0}
    for p in PAGES:
        g = load(HERE / "results" / "baseline" / "transcripts" / f"R0_p{p}.md")
        q = load(HERE / "results" / "qwen_out" / "t0" / f"R0_p{p}.md")
        page = Image.open(HERE / f"R0_p{p}.jpg")
        fixed, last = [], 0
        for n, (i1, i2, gs, qs) in enumerate(suspects(g, q)):
            left, right = g[max(0, i1 - CTX):i1], g[i2:i2 + CTX]
            key = f"p{p}_{n}"
            if key not in calls:
                box_text = ask(page, LOCATE.format(text=left + gs + right))
                m = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", box_text)
                crop_text = ""
                if m:
                    y0, x0, y1, x1 = (int(v) / 1000 for v in m.groups())
                    W, H = page.size
                    box = (max(0, (x0 - PAD) * W), max(0, (y0 - PAD) * H), min(W, (x1 + PAD) * W), min(H, (y1 + PAD) * H))
                    crop = page.crop(tuple(map(int, box)))
                    crop = crop.resize((crop.width * SCALE, crop.height * SCALE), Image.LANCZOS)
                    crop.save(OUT / "crops" / f"{key}.jpg", quality=92)
                    crop_text = ask(crop, REREAD)
                calls[key] = {"gemini": gs, "qwen": qs, "context": [left, right], "box": box_text, "crop": crop_text}
                calls_f.write_text(json.dumps(calls, ensure_ascii=False, indent=1), encoding="utf-8")
                print(key, calls[key], flush=True)
            c = calls[key]
            cv = crop_vote(text_only(c["crop"]), left, right, [gs, qs])
            votes = [gs, qs] + ([cv] if cv is not None else [])
            win = qs if votes.count(qs) >= 2 else gs
            fixed += [g[last:i1], win]
            last = i2
            log.append(f"| p{p} | {left}【{gs}】{right} | {gs or '∅'} | {qs or '∅'} | {cv if cv is not None else '棄權'}"
                       f" | {win or '∅'} | {text_only(c['crop'])[:30]} |")
        new = "".join(fixed) + g[last:]
        (OUT / "transcripts" / f"R0_p{p}.md").write_text(new + "\n", encoding="utf-8")
        ref = text_only(gold[p])
        tot["N"] += len(ref)
        tot["base"] += sum(edit_counts(ref, g)[:2])
        tot["new"] += sum(edit_counts(ref, new)[:2])
    rep = ["# 找到可疑處就重讀，再由程式多數決（Gemini × Qwen，重讀用 Gemini）", "",
           f"- Gemini 整頁讀：{tot['base']}/{tot['N']}（{tot['base'] / tot['N']:.1%}）",
           f"- 投票修正後：**{tot['new']}/{tot['N']}（{tot['new'] / tot['N']:.1%}）**",
           f"- 可疑處：{len(log)} 個", "",
           "| 頁 | 可疑處（Gemini 的上下文） | Gemini | Qwen | 裁切重讀 | 投票結果 | 裁切讀出（前 30 字） |",
           "|---|---|---|---|---|---|---|", *log]
    (OUT / "decisions.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
