"""R1 systems 2 and 3 (handoff/R1設計.md §5). Every step reuses the R0 code and parameters.

    here:     python eval/r1/run_r1.py sys2       Gemini reads the 24 pages through the app, then answers 96
    here:     python eval/r1/run_r1.py bundle     results/bundle/: pages + the app's image prompt, for the GPU box
    GPU box:  python run_r1.py qwen               Qwen3-VL-8B whole-page reads, temperature 0 -> qwen/

System 2 is the app as a user runs it: one category per subject, each page uploaded to its
subject (add_image_note), nothing corrected, each question asked in its subject (rag_answer).
Like run_baseline.py it clears HF_TOKEN and uses a scratch store before importing the app.
Outputs go to eval/r1/results/ (gitignored). Every step resumes where it stopped.
RUN=r2 in the environment runs the same steps on eval/r2 (R2_pNN.jpg, eval/r2/results/), with
diagram lines left out of the vote (R2設計 §11).
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUN = os.environ.get("RUN", "r1")                         # RUN=r2: the same steps on eval/r2 (R2設計)
DATA = HERE.parent / RUN
RES = DATA / "results"
P = RUN.upper() + "_p"                                    # page files R1_p01.jpg / R2_p01.jpg
SKIP_FIG = RUN != "r1"                                    # R2設計 §11; R1 stays as it was run
QWEN = "Qwen/Qwen3-VL-8B-Instruct"
MODEL = "gemini-3.1-flash-lite"
SUBJECTS = {"地科": range(1, 7), "生物": range(7, 13), "歷史": range(13, 19), "地理": range(19, 25)}
sys.path.insert(0, str(ROOT / "eval" / "r0"))           # R0's score / run_reread / run_baseline


def page_path(n: int) -> Path:
    return DATA / f"{P}{n:02d}.jpg"


def questions() -> list:
    """[{id, subject, question}] in file order; the subject from the table that maps question ids to subjects."""
    text = (DATA / "題組與標準答案.md").read_text(encoding="utf-8")
    subject = {}
    for name, spans in re.findall(r"^\| (地科|生物|歷史|地理) \| [^|]+ \| ([^|]+) \|", text, re.M):
        for c, a, b in re.findall(r"([A-D])(\d+)–[A-D](\d+)", spans):
            subject.update({f"{c}{i}": name for i in range(int(a), int(b) + 1)})
    out = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) in (3, 4) and re.fullmatch(r"[A-D]\d+", cells[0]):
            out.append({"id": cells[0], "subject": subject[cells[0]], "question": cells[1]})
    assert len(out) == 96 and len({q["id"] for q in out}) == 96, "expected 96 distinct questions"
    return out


def app(store: Path):
    """The app's rag_core on a scratch store: must run before anything imports the app."""
    os.environ["HF_TOKEN"] = ""
    os.environ["VECTORSTORE_ROOT"] = str(store)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "eval" / "r0"))
    from app import rag_core
    assert rag_core.resolve_model(MODEL) == MODEL
    return rag_core


def ingest_and_answer(out: Path, user: str, add_page):
    """Shared by systems 2 and 3: four categories, 24 pages via add_page(rag_core, n, category),
    then the 96 questions. answers.json is rewritten after every question."""
    rag_core = app(out / "store")
    from run_baseline import git_state, retry
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    if not (out / "meta.json").is_file():
        import hashlib
        import inspect
        from datetime import datetime
        prompts = inspect.getsource(rag_core.describe_image) + rag_core.PROMPT_TEMPLATE
        (out / "meta.json").write_text(json.dumps({
            "started": datetime.now().isoformat(timespec="seconds"), "model": MODEL, "git": git_state(),
            "prompt_sha256": hashlib.sha256(prompts.encode("utf-8")).hexdigest()[:16]},
            ensure_ascii=False, indent=1), encoding="utf-8")
    cats = {c["name"]: c["id"] for c in rag_core.list_categories(user)}
    for subject, pages in SUBJECTS.items():
        if subject not in cats:
            cats[subject] = rag_core.create_category(user, subject)["id"]
        for n in pages:
            f = out / "transcripts" / f"{P}{n:02d}.md"
            if not f.is_file():
                retry(lambda: add_page(rag_core, n, cats[subject]), f.name)
                f.write_text(rag_core.get_note_text(user, page_path(n).name) or "", encoding="utf-8")
                print(f.name, flush=True)
    path = out / "answers.json"
    done = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))} if path.is_file() else {}
    for q in questions():
        if q["id"] in done and done[q["id"]].get("answer") is not None:
            continue
        rec = dict(q)
        try:
            r = retry(lambda: rag_core.rag_answer(user, q["question"], model=MODEL, category=cats[q["subject"]]), q["id"])
            rec.update(answer=r["answer"], sources=r["sources"], dropped=r["dropped"])
        except Exception as e:                                   # noqa: BLE001 - recorded, run continues
            rec.update(answer=None, error=f"{type(e).__name__}: {e}")
        done[q["id"]] = rec
        path.write_text(json.dumps(list(done.values()), ensure_ascii=False, indent=1), encoding="utf-8")
        print(q["id"], flush=True)


def sys2():
    def add(rag_core, n, cat):
        p = page_path(n)
        rag_core.add_image_note(RUN, p.name, str(p), source=f"{RUN}/{p.name}", model=MODEL, category=cat)
    ingest_and_answer(RES / "sys2", RUN, add)


def pilot():
    """R2設計 §9: R1's pages re-rendered at another setting (handwrite.py render M S -> _mM_bS/),
    read once by Gemini through the app as in system 2, scored like the recognition layer. No answers.
        python eval/r1/run_r1.py pilot _m1.5_b42"""
    src = HERE / sys.argv[2]
    out = RES / f"pilot{src.name}"
    rag_core = app(out / "store")
    from run_baseline import retry
    import score as S
    from handwrite import parse_notes
    from score_r1 import gold_text
    notes = parse_notes(HERE / "筆記稿.md")
    assert all((src / f"p{n:02d}.jpg").is_file() for n in notes), f"render all 24 pages into {src.name} first"
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    rows, N, E = [], 0, 0
    for n in sorted(notes):
        f, p = out / "transcripts" / f"p{n:02d}.md", src / f"p{n:02d}.jpg"
        if not f.is_file():
            retry(lambda: rag_core.add_image_note("r2", p.name, str(p), source=f"r2/{p.name}", model=MODEL), f.name)
            f.write_text(rag_core.get_note_text("r2", p.name) or "", encoding="utf-8")
        ref = S.text_only(gold_text(n, notes))
        s, d, _ = S.edit_counts(ref, S.text_only(S.model_body(f.read_text(encoding="utf-8"))))
        rows.append(f"| p{n} | {len(ref)} | {s} | {d} |")
        N, E = N + len(ref), E + s + d
    rep = [f"# 可行性試讀：{src.name}（{MODEL}）", "", f"漏/錯字 {E}/{N} = {E / N:.2%}（R1 原設定：3/3128 = 0.10%）", "",
           "| 頁 | 標準字數 | 錯字 S | 漏字 D |", "|---|---|---|---|"] + rows
    (out / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(rep[2])


def bundle():
    src = (ROOT / "app" / "rag_core.py").read_text(encoding="utf-8")
    body = src[src.index("def describe_image"):]
    prompt = re.search(r'prompt = """(.*?)"""', body, re.S).group(1).replace("\\\\", "\\")
    out = RES / "bundle"
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    shutil.copy(__file__, out / "run_r1.py")
    for n in range(1, 25):
        shutil.copy(page_path(n), out / "pages")
    print(out)


def qwen():
    """On the GPU box, from inside the bundle folder: the same reader as R0's run_qwen.py, t0 only."""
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
    import transformers
    Path("qwen/meta.json").write_text(json.dumps({
        "model": QWEN, "transformers": transformers.__version__, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name()}, indent=1), encoding="utf-8")


# --- system 3: flag, locate, crop, re-read, vote (R0 11.12 / synth 11.13, parameters unchanged) --------

def readings(n: int) -> tuple:
    """(Gemini raw, Gemini text_only, Qwen text_only) of page n. Gemini's is system 2's stored note."""
    from score import model_body, text_only
    raw = (RES / "sys2" / "transcripts" / f"{P}{n:02d}.md").read_text(encoding="utf-8")
    q = (RES / "qwen" / f"{P}{n:02d}.md").read_text(encoding="utf-8")
    return raw, text_only(model_body(raw)), text_only(model_body(q))


def reread():
    """run_synth.reread() for the R1 pages: same prompts, context, padding, scale and model."""
    import io
    from PIL import Image
    rag_core = app(RES / "reread" / "store")
    from google.genai import types
    from run_baseline import retry
    from run_reread import CTX, LOCATE, MODEL as RMODEL, PAD, REREAD, SCALE, suspects

    def ask(img, prompt):
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=92)
        return retry(lambda: rag_core._vision_generate(
            [types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), types.Part.from_text(text=prompt)],
            {"temperature": 0, "top_p": 0.95, "top_k": 20}, model=RMODEL).text or "", prompt[:10])

    out = RES / "reread"
    (out / "crops").mkdir(parents=True, exist_ok=True)
    calls_f = out / "calls.json"
    calls = json.loads(calls_f.read_text(encoding="utf-8")) if calls_f.is_file() else {}
    for n in range(1, 25):
        raw, g, q = readings(n)
        mask = fig_mask(raw) if SKIP_FIG else set()
        page = Image.open(page_path(n))
        for i, (i1, i2, gs, qs) in enumerate(suspects(g, q)):
            k = f"p{n:02d}_{i}"
            if k in calls or in_fig(i1, i2, mask):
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


# R2設計 §11: a diagram line (an arrow between two nodes) takes no part in the vote. Two readers
# write the same diagram in different shapes (edge list, chain, node list), and the comparison
# cannot tell "read one more word" from "wrote it another way" (R1: 4 of 4 changes were that).
FIG = re.compile(r"→|←|->|⟶|⇒|\\[a-zA-Z]*(?:right|left)arrow|\\to(?![a-z])|從「[^」]+」到「")


def fig_mask(raw: str) -> set:
    """Positions in text_only(model_body(raw)) that come from a diagram line of this reading."""
    from score import model_body, text_only
    body = model_body(raw)
    parts = [(text_only(line), bool(FIG.search(line))) for line in body.split("\n")]
    assert "".join(p for p, _ in parts) == text_only(body), "text_only is not line by line"
    mask, k = set(), 0
    for p, fig in parts:
        if fig:
            mask.update(range(k, k + len(p)))
        k += len(p)
    return mask


def in_fig(i1: int, i2: int, mask: set) -> bool:
    """A difference touching a diagram line; an insertion (i1 == i2) by the characters around it."""
    return any(t in mask for t in range(max(0, i1 - 1), max(i2, i1 + 1)))


def vote_fixes(n: int, calls: dict, skip_fig: bool = SKIP_FIG) -> list:
    """[(g_start, g_end, winner, votes)] for page n: Gemini, Qwen and the crop re-read, two of three
    win, else Gemini's stays (synth voted(), rule 'r0', base gemini). Readings are compared in
    simplified form (OpenCC) so a crop read in simplified characters does not abstain."""
    from opencc import OpenCC
    from run_reread import CTX, crop_vote, suspects
    from score import text_only
    s = OpenCC("t2s").convert
    raw, g, q = readings(n)
    mask = fig_mask(raw) if skip_fig else set()
    out = []
    for i, (i1, i2, gs, qs) in enumerate(suspects(g, q)):        # i stays the index of calls.json
        if in_fig(i1, i2, mask):
            continue
        L, R = g[max(0, i1 - CTX):i1], g[i2:i2 + CTX]
        v = crop_vote(s(text_only(calls.get(f"p{n:02d}_{i}", {}).get("crop", ""))), s(L), s(R), [s(gs), s(qs)])
        cv = None if v is None else gs if v == s(gs) else qs
        votes = [gs, qs, cv]
        out.append((i1, i2, qs if votes.count(qs) >= 2 else gs, votes))
    return out


def apply_to_raw(raw: str, fixes: list) -> tuple:
    """Put the voted spans (positions in text_only(model_body(raw))) back into the stored note, so
    system 3 answers from the same formatted text as system 2 with only the voted characters
    changed. Each raw character's own text_only form is aligned with the page's text_only form; a
    fix whose span does not map onto raw characters one to one is left out and counted."""
    from score import model_body, text_only
    g = text_only(model_body(raw))
    flat, where = [], []
    for k, ch in enumerate(raw):
        for c in text_only(ch):
            flat.append(c)
            where.append(k)
    gpos = {}                                            # g index -> raw index
    from difflib import SequenceMatcher
    for op, a1, a2, b1, b2 in SequenceMatcher(None, "".join(flat), g, autojunk=False).get_opcodes():
        if op == "equal":
            gpos.update({b1 + t: where[a1 + t] for t in range(b2 - b1)})
    drop, put, done, skipped = set(), {}, 0, 0
    for i1, i2, win, _ in fixes:
        if win == g[i1:i2]:
            continue
        span = [gpos.get(t) for t in range(i1, i2)]
        at = span[0] if span else gpos.get(i1, gpos.get(i1 - 1, -2) + 1 if i1 else None)
        if None in span or at is None or at < 0:
            skipped += 1
            continue
        # only the voted characters change: punctuation or a line break between them stays put
        drop.update(span)
        put[at] = put.get(at, "") + win
        done += 1
    raw = "".join(put.get(k, "") + ("" if k in drop else ch) for k, ch in enumerate(raw)) + put.get(len(raw), "")
    return raw, done, skipped


def sys3():
    calls = json.loads((RES / "reread" / "calls.json").read_text(encoding="utf-8"))
    out = RES / "sys3"
    (out / "voted").mkdir(parents=True, exist_ok=True)
    log = ["| 頁 | 可疑處 | Gemini | Qwen | 裁切重讀 | 結果 |", "|---|---|---|---|---|---|"]
    tot = [0, 0]
    for n in range(1, 25):
        raw, g, _ = readings(n)
        fixes = vote_fixes(n, calls)
        new, done, skipped = apply_to_raw(raw, fixes)
        tot[0] += done
        tot[1] += skipped
        (out / "voted" / f"{P}{n:02d}.md").write_text(new, encoding="utf-8")
        for i1, i2, win, (gs, qs, cv) in fixes:
            log.append(f"| p{n} | {g[max(0, i1 - 6):i1]}【{gs}】{g[i2:i2 + 6]} | {gs or '∅'} | {qs or '∅'} | "
                       f"{'棄權' if cv is None else cv or '∅'} | {win or '∅'} |")
    (out / "decisions.md").write_text("\n".join([f"# 重讀投票：改動 {tot[0]} 處，無法對回原稿而略過 {tot[1]} 處", ""] + log) + "\n",
                                      encoding="utf-8")
    print(f"voted: {tot[0]} changes applied, {tot[1]} skipped")

    def add(rag_core, n, cat):
        p = page_path(n)
        text = (out / "voted" / f"{P}{n:02d}.md").read_text(encoding="utf-8")
        # the app's own store path for a described image, with the voted text as the description
        rag_core._add_described_note(RUN, p.name, str(p), text, "image", f"{RUN}/{p.name}", category=cat)
    ingest_and_answer(out, RUN, add)


def figtest():
    """R2設計 §11 backtest on R1: the frozen re-reads voted again with diagram lines left out. Passes
    if no page gains a recognition error over R1's own vote. No model is called."""
    import score as S
    from handwrite import parse_notes
    from score_r1 import gold_text
    notes = parse_notes(HERE / "筆記稿.md")
    calls = json.loads((RES / "reread" / "calls.json").read_text(encoding="utf-8"))
    rows, worse, tot = [], [], [0, 0, 0, 0, 0]
    for n in sorted(notes):
        ref = S.text_only(gold_text(n, notes))
        err = lambda txt: sum(S.edit_counts(ref, S.text_only(S.model_body(txt)))[:2])
        raw = readings(n)[0]
        old = (RES / "sys3" / "voted" / f"R1_p{n:02d}.md").read_text(encoding="utf-8")
        new, done, _ = apply_to_raw(raw, vote_fixes(n, calls, skip_fig=True))
        e = (err(raw), err(old), err(new))
        k = (len(vote_fixes(n, calls)), len(vote_fixes(n, calls, skip_fig=True)))
        tot = [a + b for a, b in zip(tot, e + k)]
        if e[2] > e[1]:
            worse.append(f"p{n}")
        if e[1] != e[2] or k[0] != k[1] or e[0] != e[2]:
            rows.append(f"| p{n} | {e[0]} | {e[1]} | {e[2]} | {k[0]} | {k[1]} | {done} |")
    rep = ["# 圖不參與投票：R1 回測（R2設計 §11）", "",
           f"{'通過' if not worse else '不通過：' + '、'.join(worse) + ' 比原本的投票多錯'}。"
           f"漏/錯字：系統 2 {tot[0]}，R1 投票 {tot[1]}，圖不參與 {tot[2]}；投票的可疑處 {tot[3]} → {tot[4]}。", "",
           "只列有差別的頁。", "", "| 頁 | 系統 2 錯＋漏 | R1 投票 | 圖不參與 | 可疑處（R1） | 可疑處（新） | 新的改動 |",
           "|---|---|---|---|---|---|---|"] + rows
    (RES / "figtest.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


def selftest():
    """apply_to_raw on system 2's real transcripts: replacing, deleting and inserting at random
    CJK spans must give exactly the edited text_only string, every page."""
    import random
    from score import model_body, text_only
    rnd, n_ok, n_skip = random.Random(0), 0, 0
    for n in range(1, 25):
        raw = (RES / "sys2" / "transcripts" / f"R1_p{n:02d}.md").read_text(encoding="utf-8")
        g = text_only(model_body(raw))
        for _ in range(20):
            i1 = rnd.randrange(len(g) - 3)
            i2 = i1 + rnd.choice([0, 1, 2])
            win = rnd.choice(["", "測", "測試"])
            if win == g[i1:i2]:
                continue
            new, done, skipped = apply_to_raw(raw, [(i1, i2, win, None)])
            if skipped:
                n_skip += 1
                continue
            assert text_only(model_body(new)) == g[:i1] + win + g[i2:], (n, i1, i2, win)
            n_ok += 1
    assert n_skip <= n_ok // 20, f"too many unmappable spans: {n_skip}"
    print(f"selftest ok: {n_ok} edits exact, {n_skip} skipped")


def sheet():
    """System 1's question sheet: the 96 questions grouped by notebook, the chat instruction copied
    verbatim from R0's sheet (R1設計.md §5), blank answer fields in the layout score.py parses."""
    path = HERE / "NotebookLM_提問單.md"
    assert not path.exists(), f"{path} exists: answers may already be in it"
    r0 = (ROOT / "eval" / "r0" / "NotebookLM_提問單.md").read_text(encoding="utf-8")
    instr = re.search(r"^ *```text\n.*?```", r0, re.S | re.M).group(0)      # keeps R0's 3-space indent
    qs = questions()
    lines = ["# R1 NotebookLM 提問單（系統 1）", "",
             "> 只有題目，沒有答案。標準答案在 `題組與標準答案.md`，提問時不要打開。",
             "> 同一套題目也問了 NoteHandler，題目文字**一字不改**。", "",
             "## 準備", "",
             "1. 開四個 notebook，各上傳該科的頁，用 `eval/r1/R1_pNN.jpg` 原檔，不要裁切或轉檔：", "",
             "   | notebook 名稱 | 來源 |", "   |---|---|"]
    lines += [f"   | R1 {s} | R1_p{min(r):02d} … R1_p{max(r):02d} |" for s, r in SUBJECTS.items()]
    lines += ["", "2. 每個 notebook 設定一樣的對話指示：「設定對話」→ 對話目標選「自訂」→ 貼上下面整段 → "
              "回答長度選「預設」→ 儲存。不要加其他說明或筆記，不要點自動產生的建議問題。", "",
              instr, "",
              "   這段和 R0 一字不差（R1設計.md 第五節：自訂指示同 R0）。", "",
              "3. 上傳後不要打開或修改來源內容。", "",
              "## 提問方式", "",
              "- 每題開新對話，貼上題目原文，只問一次，不追問、不重新產生。",
              "- 回答完整複製到「回答」欄；引用標記指到的來源檔填在「引用來源」欄，例如 `R1_p05`；沒有引用填「無」。",
              "- 截圖存在 `eval/r1/results/notebooklm/`，檔名用題號，例如 `A6.png`。", "",
              "提問日期：", "", "---"]
    for s in SUBJECTS:
        mine = [q for q in qs if q["subject"] == s]
        lines += ["", f"## R1 {s}（{len(mine)} 題）"]
        for q in mine:
            lines += ["", f"### {q['id']}", q["question"], "", "- 回答：", "- 引用來源："]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    from score import notebooklm_answers
    assert len(notebooklm_answers(path)) == 96, "score.py cannot read all 96 blank entries"
    print(f"wrote {path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"sys2": sys2, "bundle": bundle, "qwen": qwen, "reread": reread, "sys3": sys3,
     "selftest": selftest, "sheet": sheet, "pilot": pilot, "figtest": figtest}[sys.argv[1]]()
