"""R1 common-knowledge control (R1設計.md §6): the 96 frozen questions, no notes, gemini-3.1-flash-lite
at temperature 0. A question judged 正確 by the R0 rules is one the notes were not needed for.

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/r1/run_closed_book.py [r2]

With r2, R2's frozen questions (R2設計: flag, never replace). Writes eval/<run>/results/closed_book/answers.json and score.md (both gitignored). Resumes: questions
already answered are not asked again.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "r0"))
from score import parse_facts, score_answer  # noqa: E402  (R0's rules, unchanged)

MODEL = "gemini-3.1-flash-lite"
RUN = sys.argv[1] if len(sys.argv) > 1 else "r1"
DATA = HERE.parent / RUN
OUT = DATA / "results" / "closed_book"


def questions() -> dict:
    rows = {}
    for line in (DATA / "題組與標準答案.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) in (3, 4) and re.fullmatch(r"[A-D]\d+", cells[0]):     # D rows have no page column
            rows[cells[0]] = cells[1]
    return rows


def ask(client, q: str) -> str:
    from google.genai import types
    for wait in (5, 20, 60, 0):
        try:
            r = client.models.generate_content(model=MODEL, contents=q,
                                               config=types.GenerateContentConfig(temperature=0))
            return r.text or ""
        except Exception as e:                        # noqa: BLE001 - quota or network: wait and retry
            if not wait:
                raise
            print(f"  retry in {wait}s: {e}", file=sys.stderr)
            time.sleep(wait)


def main():
    from dotenv import load_dotenv
    from google import genai
    load_dotenv(ROOT / ".env")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY_PRIMARY"])
    qs, keys = questions(), parse_facts(DATA / "關鍵事實.md")
    assert len(qs) == 96 and set(qs) == set(keys), "question set and key facts disagree"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "answers.json"
    done = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
    for qid, q in qs.items():
        if qid not in done:
            done[qid] = {"id": qid, "question": q, "answer": ask(client, q)}
            path.write_text(json.dumps(list(done.values()), ensure_ascii=False, indent=1), encoding="utf-8")
            print(qid, flush=True)

    lines = [f"# {RUN.upper()} 常識對照：{MODEL}，溫度 0，不附筆記", "",
             "| 題 | 判定 | 事實 | 不可出現 |", "|---|---|---|---|"]
    known = []
    for qid in qs:
        r = score_answer(done[qid]["answer"], set(), keys[qid], abstain=qid.startswith("D"))
        lines.append(f"| {qid} | {r['verdict']} | {r['found']} | {'、'.join(r['flags'])} |")
        if r["verdict"] == "正確" and not qid.startswith("D"):
            known.append(qid)
    by = {c: [q for q in known if q[0] == c] for c in "ABC"}
    lines[2:2] = [f"不看筆記也答得出來（A–C 判定正確）：{len(known)} 題。"
                  + "；".join(f"{c} {len(v)} 題（{'、'.join(v) or '—'}）" for c, v in by.items()), "",
                  "D 類不附筆記時不會回答「筆記沒有提到」，判定只列出、不計入。", ""]
    (OUT / "score.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[2])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
