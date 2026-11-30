"""Read and score the synthetic test (handoff/合成測驗設計.md sections 5-7).

    here:     python eval/synth/run_synth.py gemini      Gemini whole-page reads (the app's describe_image)
    here:     python eval/synth/run_synth.py bundle      data/bundle/: pages + the app's image prompt, for the GPU box
    GPU box:  python run_synth.py qwen                   Qwen3-VL-8B whole-page reads, temperature 0 -> qwen/
    here:     python eval/synth/run_synth.py reread      flag, locate, crop and re-read, as run_reread.py
    GPU box:  python run_third.py --only paddleocr hunyuanocr   on data/runs/reread/crops (third voters)
    here:     python eval/synth/run_synth.py score       -> data/report.md

Every step reuses the R0 code and parameters (run_reread.py, run_third.py) unchanged.
"""
import json
import math
import re
import shutil
import sys
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = HERE / "data"
RUNS = DATA / "runs"
QWEN = "Qwen/Qwen3-VL-8B-Instruct"


def pages():
    return sorted((DATA / "pages").glob("*/S_p*.jpg"))


def key(path: Path) -> str:
    return f"{path.parent.name}_{path.stem}"


def gemini():
    import os
    sys.path.insert(0, str(ROOT / "eval" / "r0"))
    from run_baseline import retry
    os.environ["HF_TOKEN"] = ""
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from app import rag_core
    out = RUNS / "gemini"
    out.mkdir(parents=True, exist_ok=True)
    for p in pages():
        f = out / f"{key(p)}.md"
        if not f.is_file():
            f.write_text(retry(lambda: rag_core.describe_image(str(p)), p.name), encoding="utf-8")
            print(f.name, flush=True)


def bundle():
    src = (ROOT / "app" / "rag_core.py").read_text(encoding="utf-8")
    body = src[src.index("def describe_image"):]
    prompt = re.search(r'prompt = """(.*?)"""', body, re.S).group(1).replace("\\\\", "\\")
    out = DATA / "bundle"
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    shutil.copy(__file__, out / "run_synth.py")
    for p in pages():
        shutil.copy(p, out / "pages" / f"{key(p)}.jpg")
    print(out)


def qwen():
    """On the GPU box, from inside the bundle folder: the same reader as run_qwen.py, t0 only."""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    prompt = Path("prompt.txt").read_text(encoding="utf-8")
    model = AutoModelForImageTextToText.from_pretrained(QWEN, dtype="auto", device_map="auto")
    proc = AutoProcessor.from_pretrained(QWEN)
    Path("qwen").mkdir(exist_ok=True)
    for p in sorted(Path("pages").glob("*.jpg")):
        f = Path("qwen") / f"{p.stem}.md"
        if f.is_file():
            continue
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")},
                                             {"type": "text", "text": prompt}]}]
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to(model.device)
        ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
        f.write_text(proc.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True), encoding="utf-8")
        print(p.stem, flush=True)


def load_pair(k):
    sys.path.insert(0, str(ROOT / "eval" / "r0"))
    from score import model_body, text_only
    rd = lambda f: text_only(model_body(f.read_text(encoding="utf-8")))
    return rd(RUNS / "gemini" / f"{k}.md"), rd(RUNS / "qwen" / f"{k}.md")


def reread():
    """run_reread.main() for these pages: same prompts, context, padding, scale and model."""
    import io
    import os
    from PIL import Image
    sys.path.insert(0, str(ROOT / "eval" / "r0"))
    from run_baseline import retry
    from run_reread import CTX, LOCATE, MODEL, PAD, REREAD, SCALE, suspects
    os.environ["HF_TOKEN"] = ""
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from app import rag_core
    from google.genai import types

    def ask(img, prompt):
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=92)
        return retry(lambda: rag_core._vision_generate(
            [types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), types.Part.from_text(text=prompt)],
            {"temperature": 0, "top_p": 0.95, "top_k": 20}, model=MODEL).text or "", prompt[:10])

    out = RUNS / "reread"
    (out / "crops").mkdir(parents=True, exist_ok=True)
    calls_f = out / "calls.json"
    calls = json.loads(calls_f.read_text(encoding="utf-8")) if calls_f.is_file() else {}
    for p in pages():
        g, q = load_pair(key(p))
        page = Image.open(p)
        for n, (i1, i2, gs, qs) in enumerate(suspects(g, q)):
            k = f"{key(p)}_{n}"
            if k in calls:
                continue
            left, right = g[max(0, i1 - CTX):i1], g[i2:i2 + CTX]
            box_text = ask(page, LOCATE.format(text=left + gs + right))
            m = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", box_text)
            crop_text = ""
            if m:
                y0, x0, y1, x1 = (int(v) / 1000 for v in m.groups())
                W, H = page.size
                box = (max(0, (x0 - PAD) * W), max(0, (y0 - PAD) * H), min(W, (x1 + PAD) * W), min(H, (y1 + PAD) * H))
                crop = page.crop(tuple(map(int, box)))
                crop = crop.resize((crop.width * SCALE, crop.height * SCALE), Image.LANCZOS)
                crop.save(out / "crops" / f"{k}.jpg", quality=92)
                crop_text = ask(crop, REREAD)
            calls[k] = {"gemini": gs, "qwen": qs, "context": [left, right], "box": box_text, "crop": crop_text}
            calls_f.write_text(json.dumps(calls, ensure_ascii=False, indent=1), encoding="utf-8")
            print(k, gs, qs, flush=True)
    shutil.copy(ROOT / "eval" / "r0" / "run_third.py", out / "run_third.py")


# --- scoring ---------------------------------------------------------------------------------

def item_reading(gold: str, out: str, start: int, length: int) -> str:
    """What the reading has where the gold has [start, start+length): equal parts kept, any
    replaced or inserted run touching the span taken whole."""
    got = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, gold, out, autojunk=False).get_opcodes():
        lo, hi = max(i1, start), min(i2, start + length)
        if op == "equal" and lo < hi:
            got.append(out[j1 + lo - i1:j1 + hi - i1])
        elif op != "equal" and (lo < hi or (op == "insert" and start < i1 < start + length)):
            got.append(out[j1:j2])
    return "".join(got)


def voted(g, q, base, third, k_prefix, rule):
    """Page text after the vote. third: {crop key: OCR text} or None for Gemini's own re-read.
    rule 'r0': Gemini, Qwen, one crop re-read; 'one': one vote per model (design 7.5)."""
    from opencc import OpenCC
    from run_reread import CTX, crop_vote, suspects
    from score import text_only
    s = OpenCC("t2s").convert
    calls = json.loads((RUNS / "reread" / "calls.json").read_text(encoding="utf-8"))
    own, out, last = (g, [], 0) if base == "gemini" else (q, [], 0)
    ops = [o for o in SequenceMatcher(None, g, q, autojunk=False).get_opcodes()]
    n = 0
    for op, i1, i2, j1, j2 in ops:
        if op == "equal" or max(i2 - i1, j2 - j1) > 6:
            continue
        k = f"{k_prefix}_{n}"
        n += 1
        gs, qs = g[i1:i2], q[j1:j2]
        L, R = g[max(0, i1 - CTX):i1], g[i2:i2 + CTX]

        def cv(text):
            v = crop_vote(s(text_only(text)), s(L), s(R), [s(gs), s(qs)])
            return None if v is None else gs if v == s(gs) else qs
        gem = cv(calls.get(k, {}).get("crop", ""))
        if rule == "r0":
            votes = [gs, qs, gem if third is None else cv(third.get(k, ""))]
        else:
            votes = [gem if gem is not None else gs, qs, cv(third.get(k, ""))]
        mine, theirs = (gs, qs) if base == "gemini" else (qs, gs)
        win = theirs if votes.count(theirs) >= 2 else mine
        a, b = (i1, i2) if base == "gemini" else (j1, j2)
        out += [own[last:a], win]
        last = b
    return "".join(out) + own[last:]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def score():
    sys.path.insert(0, str(ROOT / "eval" / "r0"))
    gold = json.loads((DATA / "gold.json").read_text(encoding="utf-8"))
    third = {r: {f.stem: f.read_text(encoding="utf-8") for f in (RUNS / "third" / r).glob("*.txt")}
             for r in ("paddleocr", "hunyuanocr") if (RUNS / "third" / r).is_dir()}
    conds = {"Gemini 整頁（baseline）": lambda g, q, k: g, "Qwen 整頁": lambda g, q, k: q,
             "**重讀投票（主要）**": lambda g, q, k: voted(g, q, "gemini", None, k, "r0")}
    for r, t in third.items():
        conds[f"第三票 {r}"] = lambda g, q, k, t=t: voted(g, q, "gemini", t, k, "r0")
        conds[f"一個模型一票（{r}）"] = lambda g, q, k, t=t: voted(g, q, "gemini", t, k, "one")
    conds["Qwen ＋重讀投票"] = lambda g, q, k: voted(g, q, "qwen", None, k, "r0")
    res = {c: [] for c in conds}                     # per item: (font, class, direction, outcome)
    other = {c: [0, 0] for c in conds}               # control characters: errors, total
    for font, pg in gold["fonts"].items():
        for page in pg:
            k = f"{font}_{page['page']}"
            g, q = load_pair(k)
            ref = page["text"]
            mask = [False] * len(ref)
            for it in page["items"]:
                for i in range(it["start"], it["start"] + len(it["target"])):
                    mask[i] = True
            for c, f in conds.items():
                t = f(g, q, k)
                for it in page["items"]:
                    got = item_reading(ref, t, it["start"], len(it["target"]))
                    o = "對" if got == it["target"] else "換成另一種寫法" if got == it["other"] else "其他錯誤"
                    res[c].append((font, it["class"], it["direction"], o))
                other[c][0] += sum(not mask[i] for op, i1, i2, *_ in
                                   SequenceMatcher(None, ref, t, autojunk=False).get_opcodes()
                                   if op != "equal" for i in range(i1, i2))   # misread or dropped control chars
                other[c][1] += mask.count(False)
    base = res["Gemini 整頁（baseline）"]
    lines = ["# 合成測驗結果", "", f"測試項 {len(base)}（{len(gold['fonts'])} 套字型 × {gold['items']} 項）。", "",
             "| 讀法 | 測試項讀錯 | 換成另一種寫法 | 其他錯誤 | 和 baseline 比：改對／改錯 | McNemar p | 對照字漏/錯 |",
             "|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        wrong = sum(o != "對" for *_, o in r)
        swap = sum(o == "換成另一種寫法" for *_, o in r)
        fixed = sum(a[3] != "對" and b[3] == "對" for a, b in zip(base, r))
        broke = sum(a[3] == "對" and b[3] != "對" for a, b in zip(base, r))
        p = "—" if r is base else f"{mcnemar(fixed, broke):.3f}"
        e, n = other[c]
        lines.append(f"| {c} | {wrong}/{len(r)} | {swap} | {wrong - swap} | {fixed}／{broke} | {p} | {e}/{n}（{e / n:.1%}） |")
    lines += ["", "## 依方向（換成另一種寫法／該方向測試項數）", "", "| 讀法 | " + " | ".join(
        d := sorted({x[2] for x in base})) + " | 辰宇 | 小賴 |", "|---|" + "---|" * (len(d) + 2)]
    for c, r in res.items():
        cells = [f"{sum(o == '換成另一種寫法' for f, _, dd, o in r if dd == x)}/{sum(dd == x for _, _, dd, _ in r)}" for x in d]
        cells += [f"{sum(o != '對' for f, *_, o in r if f == ft)}/{sum(f == ft for f, *_ in r)}" for ft in ("chenyu", "xiaolai")]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += ["", "字型兩欄是讀錯（含其他錯誤）的測試項數。主要結果是「重讀投票（主要）」對 baseline 的 McNemar 精確檢定（雙尾）。"]
    (DATA / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def selftest():
    assert item_reading("今天蒸氣機壞了", "今天蒸汽機壞了", 2, 2) == "蒸汽"
    assert item_reading("今天蒸氣機壞了", "今天蒸氣機壞了", 2, 2) == "蒸氣"
    assert item_reading("今天蒸氣機壞了", "今天機壞了", 2, 2) == ""
    assert abs(mcnemar(8, 1) - 0.0390625) < 1e-9 and mcnemar(0, 0) == 1.0
    print("selftest ok")


if __name__ == "__main__":
    {"gemini": gemini, "bundle": bundle, "qwen": qwen, "reread": reread, "score": score,
     "selftest": selftest}[sys.argv[1]]()
