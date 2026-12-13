"""R1/R2 scoring (R1設計.md §6–8, R2設計.md): R0's score.py rules. Nothing here calls a model. RUN=r2 scores eval/r2.

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/r1/score_r1.py

Systems: 1 NotebookLM (once NotebookLM_提問單.md has answers), 2 results/sys2, 3 results/sys3.
Writes results/score.md (gitignored).
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path[:0] = [str(HERE), str(HERE.parent / "r0")]
import score as S  # noqa: E402  (R0's rules, unchanged)
from handwrite import parse_notes  # noqa: E402
from run_r1 import DATA, P, RES, RUN, SUBJECTS, questions  # noqa: E402  (RUN=r2: R2設計)

TYPES = "ABCD"


def correct(qid: str, r: dict) -> bool:
    """§6: 「部分」 counts as wrong; a D answer must also cite nothing."""
    return r["verdict"] == "正確" and (not qid.startswith("D") or r["citation"] == "正確")


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar: binomial test of the discordant pairs at p = 1/2."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def gold_pages(path: Path) -> dict:
    """筆記稿 in the shape S.Grounding reads: written lines, diagram node names and labels as
    cells, diagram arrows as edges. R1 diagrams have no colours, so rule 3 finds nothing."""
    out = {}
    for n, (title, items) in parse_notes(path).items():
        pg = {"cells": [title], "edges": [], "notes": []}
        for kind, _, text in items:
            if kind != "fig":
                pg["cells"].append(text)
                continue
            for src, dst, label in re.findall(r"^- (.+?) → (.+?)，箭頭寫「(.+?)」", text, re.M):
                pg["edges"].append((src, dst, label, ""))
                pg["cells"] += [src, dst, label]
        out[n] = pg
    return out


def gold_text(n: int, notes: dict) -> str:
    """What a reader sees as text on page n: title, headings, body. Diagrams are not text (§6)."""
    title, items = notes[n]
    return "\n".join([title] + [t for k, _, t in items if k != "fig"])


def main():
    keys = S.parse_facts(DATA / "關鍵事實.md")
    qs = questions()
    assert len(keys) == 96 and set(keys) == {q["id"] for q in qs}
    ids = [q["id"] for q in qs]
    refuse = keys["D1"]["facts"][0]

    closed = {r["id"]: r["answer"] for r in json.loads((RES / "closed_book" / "answers.json").read_text(encoding="utf-8"))}
    cb = {q: S.score_answer(closed[q], set(), keys[q], False) for q in ids if q[0] != "D"}
    # R2設計 變更紀錄 2026-12-13: a closed-book 「正確」 that also says a 不可出現 (real-world) term is not counted.
    known = {q for q, r in cb.items() if r["verdict"] == "正確" and not (RUN == "r2" and r["flags"])}
    assert RUN != "r2" or len(known) == 34, len(known)

    systems = []
    lm = S.notebooklm_answers(DATA / "NotebookLM_提問單.md", RUN.upper()) if (DATA / "NotebookLM_提問單.md").exists() else {}
    if sum(bool(a.strip()) for a, _ in lm.values()) == 96:
        systems.append(("系統 1 NotebookLM", lm, None))
    for k, name in (("sys2", "系統 2 NoteHandler"), ("sys3", "系統 3 ＋重讀投票")):
        if (RES / k / "answers.json").exists():
            systems.append((name, S.notehandler_answers(RES / k, RUN.upper()), RES / k / "transcripts"))

    res = {name: {q: S.score_answer(a[q][0], a[q][1], keys[q], q.startswith("D")) for q in ids}
           for name, a, _ in systems}
    ok = {name: {q for q in ids if correct(q, r[q])} for name, r in res.items()}

    out = [f"# {RUN.upper()} 機械評分", "",
           f"系統：{'、'.join(n for n, *_ in systems)}。"
           + ("" if len(systems) == 3 else "有系統還沒有回答，相關比較待補。"), "",
           "判定照 R0 的 `score.py`：關鍵事實全部出現為正確，「部分」算錯；D 類要回答筆記沒有提到，而且不能引用任何頁。", "",
           "## 答對題數", "",
           "| 系統 | A | B | C | D | 合計 | 排除常識題 |", "|---|---|---|---|---|---|---|"]
    for name in res:
        cells = [f"{sum(q in ok[name] for q in ids if q[0] == t)}/{sum(q[0] == t for q in ids)}" for t in TYPES]
        rest = [q for q in ids if q not in known]
        out.append(f"| {name} | " + " | ".join(cells)
                   + f" | {len(ok[name])}/96 | {sum(q in ok[name] for q in rest)}/{len(rest)} |")
    out += ["", f"常識對照（不附筆記問 Gemini）答得出來的 A–C 題：{len(known)} 題，"
            f"「排除常識題」欄是去掉這 {len(known)} 題後的 {96 - len(known)} 題。"]

    # Paired comparisons: the primary one needs system 1.
    def pair(a, b, subset, label):
        b_only = sum(q in ok[a] and q not in ok[b] for q in subset)
        c_only = sum(q in ok[b] and q not in ok[a] for q in subset)
        both = sum(q in ok[a] and q in ok[b] for q in subset)
        return f"| {label} | {len(subset)} | {both} | {b_only} | {c_only} | {mcnemar(b_only, c_only):.3f} |"

    names = list(res)
    out += ["", "## 配對比較", "",
            "| 比較 | 題數 | 兩邊都對 | 只有前者對 | 只有後者對 | McNemar 精確 p（雙尾） |", "|---|---|---|---|---|---|"]
    rest = [q for q in ids if q not in known]
    s1, s2, s3 = (next((n for n in names if n.startswith(f"系統 {i}")), None) for i in (1, 2, 3))
    if RUN == "r1" and s1 and s3:
        out.append(pair(s3, s1, ids, "**主要：系統 3 對系統 1**"))
        out.append(pair(s3, s1, rest, "系統 3 對系統 1，排除常識題"))
    if RUN == "r1" and s2 and s3:
        out.append(pair(s2, s3, ids, "系統 2 對系統 3（只描述）"))
        out.append(pair(s2, s3, rest, "系統 2 對系統 3，排除常識題（只描述）"))
    if RUN == "r2" and s2 and s3:  # R2設計: primary = 系統 3 對系統 2, all 96 and the subset
        out.append(pair(s3, s2, ids, "**主要：系統 3 對系統 2**"))
        out.append(pair(s3, s2, rest, "**主要：系統 3 對系統 2，排除常識題**"))
    if RUN == "r2" and s1 and s3:
        out.append(pair(s3, s1, ids, "系統 3 對系統 1（次要）"))
        out.append(pair(s3, s1, rest, "系統 3 對系統 1，排除常識題（次要）"))
    if RUN == "r2":
        cf = re.findall(r"[A-D]\d+", (DATA / "題組與標準答案.md").read_text(encoding="utf-8").split("## 與現實不符的題目")[1].split("\n## ")[0])
        assert len(cf) == 20, cf
        out += ["", "## 與現實不符的 20 題", "", "| 系統 | 答對 | 有「不可出現」字（待盲評） |", "|---|---|---|"]
        out += [f"| {n} | {sum(q in ok[n] for q in cf)}/20 | {'、'.join(q for q in cf if res[n][q]['flags']) or '—'} |" for n in names]
    out += [] if not (s2 and s3) else ["", f"投票後由對變錯：{'、'.join(q for q in ids if q in ok[s2] and q not in ok[s3]) or '無'}；"
            f"由錯變對：{'、'.join(q for q in ids if q in ok[s3] and q not in ok[s2]) or '無'}。"]

    # Citations, abstention, flags.
    out += ["", "## 出處、拒答、不可出現", "",
            "| 系統 | 出處正確（96 題） | D 類正確拒答 | A–C 錯誤拒答 | 有「不可出現」字（待盲評） |", "|---|---|---|---|---|"]
    answers = {name: a for name, a, _ in systems}
    for name, r in res.items():
        cite = sum(r[q]["citation"] == "正確" for q in ids)
        d_ok = sum(q in ok[name] for q in ids if q[0] == "D")
        false_ab = [q for q in ids if q[0] != "D" and S.first_hit(S.norm(answers[name][q][0]), refuse) >= 0]
        flags = [q for q in ids if r[q]["flags"]]
        out.append(f"| {name} | {cite}/96 | {d_ok}/16 | {len(false_ab)}/80（{'、'.join(false_ab) or '—'}） | "
                   f"{len(flags)}（{'、'.join(flags) or '—'}） |")
    out += ["", "「不可出現」的字可能出現在否定句裡，照 §6 由作者在看不到系統名稱、題目順序打亂的情況下判定。"]

    # Recognition layer and H3 (systems 2, 3).
    notes = parse_notes(DATA / "筆記稿.md")
    out += ["", "## 辨識層（系統 2、3，對照筆記稿的文字，不含圖）", "",
            "| 系統 | 標準字數 | 錯字 S | 漏字 D | 多字 I | 漏/錯字率 |", "|---|---|---|---|---|---|"]
    per_page = []
    for name, _, tdir in systems:
        if not tdir:
            continue
        tot = [0, 0, 0, 0]
        for n in sorted(notes):
            ref = S.text_only(gold_text(n, notes))
            hyp = S.text_only(S.model_body((tdir / f"{P}{n:02d}.md").read_text(encoding="utf-8")))
            s, d, i = S.edit_counts(ref, hyp)
            tot = [tot[0] + len(ref), tot[1] + s, tot[2] + d, tot[3] + i]
            per_page.append((name, n, len(ref), s, d))
        n, s, d, i = tot
        out.append(f"| {name} | {n} | {s} | {d} | {i} | {(s + d) / n:.2%} |")
    out += ["", "多字 I 包含模型對圖的文字描述，所以看「漏/錯字率」。", "",
            "| 頁 | " + " | ".join(f"{name} 錯＋漏" for name, _, t in systems if t) + " |",
            "|---|" + "---|" * sum(bool(t) for *_, t in systems)]
    for n in sorted(notes):
        out.append(f"| p{n} | " + " | ".join(str(s + d) for name, m, _, s, d in per_page if m == n) + " |")

    out += ["", "## H3：答錯的原因（§7）", "",
            "答錯或部分正確的題目，沒出現在回答裡的關鍵事實若也不在該系統對證據頁的辨識稿裡，記為「讀錯」，否則記為「回答」。", "",
            "| 系統 | 答錯題數 | 讀錯 | 回答 |", "|---|---|---|---|"]
    h3_rows = []
    for name, a, tdir in systems:
        if not tdir:
            continue
        cause = {}
        for q in ids:
            if q in ok[name] or q[0] == "D":
                continue
            t = S.norm(a[q][0])
            seen = S.norm("".join((tdir / f"{P}{p:02d}.md").read_text(encoding="utf-8") for p in sorted(keys[q]["pages"])))
            missing = [f for f in keys[q]["facts"] if S.first_hit(t, f) < 0]
            lost = [f[0] for f in missing if S.first_hit(seen, f) < 0]
            cause[q] = "讀錯" if lost else "回答"
            h3_rows.append(f"| {name} | {q} | {res[name][q]['verdict']} | {cause[q]} | {'、'.join(lost) or '—'} |")
        out.append(f"| {name} | {len(cause)} | {sum(c == '讀錯' for c in cause.values())} | "
                   f"{sum(c == '回答' for c in cause.values())} |")
    out += ["", "D 類答錯不歸因（不是辨識問題）。", "",
            "| 系統 | 題 | 判定 | 原因 | 辨識稿裡找不到的關鍵事實 |", "|---|---|---|---|---|"] + h3_rows

    # Grounding: R0's rules on R1's note draft.
    S.SUBJECT_PAGES = {s: list(r) for s, r in SUBJECTS.items()}
    S.gold_pages = gold_pages
    g = S.Grounding(DATA / "筆記稿.md", qs, extra_glue=S.prompt_texts())
    val = S.validate(g, S.standard_answers(DATA / "題組與標準答案.md", qs))
    val = [val[0], (val[2][0], "—", val[2][2], "好句：題組標準答案。R0 的壞句（筆記外的事實）有些就在 R1 筆記裡，不適用")]
    sec = S.grounding_section([(n, a) for n, a, _ in systems], g, qs, val)
    out += [l.replace("**手打的標準稿**", "**筆記稿**") for l in sec]
    out += ["", "規則 3（屬性矛盾）：圖沒有顏色或血液種類這類屬性時恆為 0。"]

    # Per-question detail.
    out += ["", "## 逐題", "", "| 題 | " + " | ".join(res) + " | 常識 |", "|---|" + "---|" * (len(res) + 1)]
    for q in ids:
        out.append(f"| {q} | " + " | ".join(f"{res[n][q]['verdict']} {res[n][q]['found']} {res[n][q]['citation']}"
                                             for n in res) + f" | {'✓' if q in known else ''} |")

    (RES / "score.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:40]))
    print(f"-> {RES / 'score.md'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    assert abs(mcnemar(0, 6) - 0.03125) < 1e-9 and mcnemar(3, 3) == 1.0 and mcnemar(0, 0) == 1.0
    main()
