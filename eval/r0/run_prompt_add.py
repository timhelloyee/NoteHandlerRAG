"""Read the 8 R0 pages with one rule of the app's image prompt added (or, with --replace N,
replacing rule N); the app is untouched.

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/r0/run_prompt_add.py --rule-file eval/r0/rules/taiwan.txt --out eval/r0/results/prompt_taiwan

Only this process changes: rag_core._vision_generate is wrapped so the text part of the
request gets the rule appended, the same way run_vote.py changes the temperature. Everything
else is describe_image itself: model, settings, post-processing. The rule must not name words
from the R0 pages, or the test leaks the answers. Writes --out: transcripts/R0_pN.md, meta.json.
Score with compare_runs.py and classify_errors.py.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from run_baseline import retry                                    # noqa: E402
from run_claude import app_prompt                                 # noqa: E402
from run_vote import PAGES                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule-file", required=True)
    ap.add_argument("--model", default="gemini-3.1-flash-lite")
    ap.add_argument("--out", required=True)
    ap.add_argument("--replace", type=int, help="replace rule N (the line starting 'N.') instead of appending")
    args = ap.parse_args()
    rule = Path(args.rule_file).read_text(encoding="utf-8").strip()
    out = Path(args.out)
    (out / "transcripts").mkdir(parents=True, exist_ok=True)

    os.environ["HF_TOKEN"] = ""                      # same isolation as run_baseline.py
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from app import rag_core
    from google.genai import types

    def edit(text: str) -> str:
        if args.replace is None:
            return text.rstrip("\n") + "\n" + rule + "\n"
        lines = text.split("\n")
        hit = [i for i, line in enumerate(lines) if line.startswith(f"{args.replace}.")]
        assert len(hit) == 1, f"rule {args.replace} not found exactly once"
        lines[hit[0]] = rule
        return "\n".join(lines)

    original = rag_core._vision_generate

    def with_rule(contents, config, model=None):
        parts = [types.Part.from_text(text=edit(p.text)) if p.text else p for p in contents]
        return original(parts, config, model=model)

    rag_core._vision_generate = with_rule
    for p in PAGES:
        f = out / "transcripts" / f"R0_p{p}.md"
        if not f.is_file():                          # resumable
            f.write_text(retry(lambda: rag_core.describe_image(str(HERE / f"R0_p{p}.jpg"), model=args.model), f"p{p}"),
                         encoding="utf-8")
            print(f"p{p} done", flush=True)
    prompt = edit(app_prompt())
    (out / "meta.json").write_text(json.dumps({
        "finished": datetime.now().isoformat(timespec="seconds"), "model": args.model, "rule": rule,
        "replace": args.replace, "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "note": "app image prompt with the rule added or replaced, in this process only",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
