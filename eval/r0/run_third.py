"""Third voters for run_reread.py: read the suspect crops with readers that are not Gemini.

    1. here:     python eval/r0/run_third.py --bundle          -> results/third_bundle/ to copy over
    2. GPU box:  pip install -U "transformers>=5.13" accelerate pillow
                 python run_third.py                            -> third_out/<reader>/<crop>.txt to copy back
    3. here:     python eval/r0/run_third.py --score eval/r0/results/third_out

The crops are the ones run_reread.py cut around each spot where Gemini and Qwen disagree.
Readers, all greedy decoding:
  paddleocr   PaddlePaddle/PaddleOCR-VL-1.5 (0.9B, OCR-specialized), its own "OCR:" prompt
  hunyuanocr  tencent/HunyuanOCR 1.5 (1B, OCR-specialized), its own text-extraction prompt,
              repetition_penalty 1.08 as on its model card
  qwen        Qwen/Qwen3-VL-8B-Instruct, the copy-exactly prompt (control: Qwen already
              casts the second vote, so as third voter it double-counts Qwen)
OCR-specialized models rewrite least in FaithC4 (Lee et al. 2026). A reader that fails to
load is skipped, the others still run. --score replays the vote of run_reread.py with each
reader as the third voter, for Gemini and for Qwen as the baseline.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REREAD = "以繁體中文逐字抄寫這張圖片中的手寫文字，照圖上實際寫的字原樣輸出，不要修正、不要改字、不要補字，也不要加任何說明。"
READERS = {"paddleocr": ("PaddlePaddle/PaddleOCR-VL-1.5", "OCR:"),
           "hunyuanocr": ("tencent/HunyuanOCR", "请提取图片中的文字内容。"),  # 1.5, its own text-extraction prompt
           "qwen": ("Qwen/Qwen3-VL-8B-Instruct", REREAD)}


def bundle():
    out = HERE / "results" / "third_bundle"
    shutil.copytree(HERE / "results" / "reread" / "crops", out / "crops", dirs_exist_ok=True)
    shutil.copy(__file__, out / "run_third.py")
    print(out, len(list((out / "crops").glob("*.jpg"))), "crops")


def read(only: list, paths: dict):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    crops = sorted(Path("crops").glob("*.jpg"))
    for name, (model_id, prompt) in READERS.items():
        if only and name not in only:
            continue
        model_id = paths.get(name, model_id)        # a local copy, e.g. downloaded from ModelScope
        out = Path("third_out") / name
        out.mkdir(parents=True, exist_ok=True)
        try:
            kw = {"trust_remote_code": True} if name == "hunyuanocr" else {}
            processor = AutoProcessor.from_pretrained(model_id, **kw)
            model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto", **kw).eval()
        except Exception as e:                       # noqa: BLE001 - skip this reader, keep the others
            print(f"{name}: could not load: {type(e).__name__}: {e}", flush=True)
            continue
        for c in crops:
            f = out / f"{c.stem}.txt"
            if f.is_file():
                continue
            msgs = [{"role": "user", "content": [{"type": "image", "image": Image.open(c).convert("RGB")},
                                                 {"type": "text", "text": prompt}]}]
            inputs = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                     **({"repetition_penalty": 1.08} if name == "hunyuanocr" else {}))  # its model card's setting
            text = processor.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            f.write_text(text, encoding="utf-8")
            print(name, c.stem, text[:60].replace("\n", " "), flush=True)
        del model
        torch.cuda.empty_cache()
    Path("third_out/meta.json").write_text(json.dumps({
        "readers": READERS, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def score(run: Path):
    from difflib import SequenceMatcher
    from opencc import OpenCC
    sys.path.insert(0, str(HERE))
    from run_reread import CTX, MAX_SPAN, crop_vote
    from run_vote import PAGES
    from score import edit_counts, gold_text_sections, model_body, text_only

    s = OpenCC("t2s").convert                        # compare script-blind: some readers answer in Simplified
    gold = gold_text_sections(HERE / "標準辨識稿.md")
    load = lambda f: text_only(model_body(f.read_text(encoding="utf-8")))
    calls = json.loads((HERE / "results" / "reread" / "calls.json").read_text(encoding="utf-8"))
    third = {"gemini": {k: v["crop"] for k, v in calls.items()}}
    for d in sorted(p for p in run.iterdir() if p.is_dir()):
        third[d.name] = {f.stem: f.read_text(encoding="utf-8") for f in d.glob("*.txt")}
    lines = ["# 第三票換成不同的讀者（同一批 55 張裁切圖）", "",
             "| 第三票 | Gemini 當 baseline | 改對／改錯 | Qwen 當 baseline | 改對／改錯 |", "|---|---|---|---|---|"]
    for name, crops in third.items():
        cells = []
        for base in ("gemini", "qwen"):
            N = before = after = good = bad = 0
            for p in PAGES:
                g = load(HERE / "results" / "baseline" / "transcripts" / f"R0_p{p}.md")
                q = load(HERE / "results" / "qwen_out" / "t0" / f"R0_p{p}.md")
                ref = text_only(gold[p])
                own, other = (g, q) if base == "gemini" else (q, g)
                out, last, n = [], 0, 0
                for op, i1, i2, j1, j2 in SequenceMatcher(None, g, q, autojunk=False).get_opcodes():
                    if op == "equal" or max(i2 - i1, j2 - j1) > MAX_SPAN:
                        continue
                    key = f"p{p}_{n}"
                    n += 1
                    gs, qs = g[i1:i2], q[j1:j2]
                    cv = crop_vote(s(text_only(crops.get(key, ""))), s(g[max(0, i1 - CTX):i1]), s(g[i2:i2 + CTX]),
                                   [s(gs), s(qs)])
                    cv = gs if cv == s(gs) and cv is not None else qs if cv is not None else None
                    mine, theirs = (gs, qs) if base == "gemini" else (qs, gs)
                    win = theirs if [mine, theirs, cv].count(theirs) >= 2 else mine
                    a, b = (i1, i2) if base == "gemini" else (j1, j2)
                    out += [own[last:a], win]
                    last = b
                new = "".join(out) + own[last:]
                N += len(ref)
                e0, e1 = sum(edit_counts(ref, own)[:2]), sum(edit_counts(ref, new)[:2])
                before, after = before + e0, after + e1
                good, bad = good + max(e0 - e1, 0), bad + max(e1 - e0, 0)
            cells += [f"{before} → **{after}**", f"每頁淨變化合計 −{good}／+{bad}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"N = 914 字。「改對／改錯」是逐頁錯字的減少與增加加總。"]
    (HERE / "results" / "third_vote.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", action="store_true")
    ap.add_argument("--score", metavar="RUN")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--model-path", nargs="*", default=[], metavar="READER=PATH", help="load a reader from a local folder")
    args = ap.parse_args()
    if args.bundle:
        bundle()
    elif args.score:
        score(Path(args.score))
    else:
        read(args.only, dict(kv.split("=", 1) for kv in args.model_path))


if __name__ == "__main__":
    main()
