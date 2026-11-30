"""Word pairs for the synthetic test, by the rules in handoff/合成測驗設計.md section 2.

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/synth/make_pairs.py [--dry-run]

Homophone, one-character-apart pairs of MOE dictionary headwords that are the same word
(cross-reference or definition similarity), both with >= 5 hits in the Academia Sinica corpus,
classed M (Taiwan vs mainland, Google Books Ngram) or F (high vs low frequency), up to 60 pairs
per class. Sinica and Ngram answers are cached (eval/r0/results/), so a rerun asks nothing new.
Writes data/pairs.json.
"""
import collections
import json
import lzma
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r0"))
DICT = HERE / "_ext" / "moedict" / "dict-revised.json.xz"
OUT = HERE / "data" / "pairs.json"
SIM, MIN_HITS, CN_RATIO, F_RATIO, PER_CLASS, SEED = 0.25, 5, 10, 3, 60, 20261130
HAN = re.compile(r"^[\u4e00-\u9fff]{2,4}$")


def bigrams(s: str) -> set:
    s = re.sub(r"如：.*", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def candidates() -> list:
    """Same-word pairs: same bopomofo, same length, one character apart, cross-referenced or
    with definitions at least SIM alike (character-bigram Jaccard, best pair of senses)."""
    entries = json.load(lzma.open(DICT, "rt", encoding="utf-8"))
    by_sound, text, defs = collections.defaultdict(set), collections.defaultdict(str), collections.defaultdict(list)
    for e in entries:
        t = e["title"]
        if not HAN.match(t):
            continue
        for h in e["heteronyms"]:
            text[t] += json.dumps(h, ensure_ascii=False)
            defs[t] += [bigrams(d["def"]) for d in h.get("definitions", [])]
            if h.get("bopomofo"):
                by_sound[h["bopomofo"]].add(t)

    def sim(a, b):
        return max((len(x & y) / len(x | y) for x in defs[a] for y in defs[b] if x and y), default=0)

    pairs = set()
    for words in by_sound.values():
        words = sorted(words)
        for i, a in enumerate(words):
            for b in words[i + 1:]:
                if len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1:
                    pairs.add((a, b))
    keep = []
    for a, b in sorted(pairs):
        xref = f"「{b}」" in text[a] or f"「{a}」" in text[b]
        if xref or sim(a, b) >= SIM:
            try:
                a.encode("cp950"), b.encode("cp950")
            except UnicodeEncodeError:
                continue
            keep.append((a, b))
    return keep


def classify(a, b, S, N, t2s):
    """('M', tw, cn) / ('F', high, low) / None, per the design's table."""
    sa, sb = t2s(a), t2s(b)
    if sa != sb:
        for x, y in ((a, b), (b, a)):                # x: Taiwan form, y: the mainland-preferred one
            if N[t2s(y)] >= CN_RATIO * N[t2s(x)] and N[t2s(y)] > 0 and S[x] >= S[y]:
                return ("M", x, y)
    hi, lo = (a, b) if S[a] >= S[b] else (b, a)
    return ("F", hi, lo) if S[hi] >= F_RATIO * S[lo] else None


def main():
    from opencc import OpenCC
    pairs = candidates()
    words = sorted({w for p in pairs for w in p})
    print(len(pairs), "candidate pairs,", len(words), "words", flush=True)
    if "--dry-run" in sys.argv:
        return
    from sinica_freq import freq
    S = {}
    for i, w in enumerate(words):
        S[w] = freq(w)
        if i % 200 == 0:
            print("sinica", i, "/", len(words), flush=True)
    pairs = [p for p in pairs if min(S[p[0]], S[p[1]]) >= MIN_HITS]
    print(len(pairs), "pairs with both forms >=", MIN_HITS, "hits", flush=True)
    from compare_ngram import ngram
    t2s = OpenCC("t2s").convert
    N = ngram([t2s(w) for p in pairs for w in p])
    classes = collections.defaultdict(list)
    for a, b in pairs:
        c = classify(a, b, S, N, t2s)
        if c:
            classes[c[0]].append({"class": c[0], "forms": [c[1], c[2]], "sinica": [S[c[1]], S[c[2]]],
                                  "ngram": [N[t2s(c[1])], N[t2s(c[2])]]})
    rng = random.Random(SEED)
    out = {k: rng.sample(v, min(PER_CLASS, len(v))) for k, v in sorted(classes.items())}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"eligible": {k: len(v) for k, v in classes.items()}, "pairs": out},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: (len(classes[k]), len(v)) for k, v in out.items()}, "->", OUT)


if __name__ == "__main__":
    main()
