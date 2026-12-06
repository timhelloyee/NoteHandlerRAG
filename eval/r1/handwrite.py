"""Handwriting-like rendering: each character is a fresh blend of two handwriting fonts.

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/r1/handwrite.py   # writes the sample page

Per character: both fonts are rasterised, turned into signed distance fields, mixed with a
random weight t (the "font blend") after aligning their strokes, then scaled,
rotated and dropped on a wobbling baseline. So the same character never comes out twice the
same, as with a real hand. Everything comes from one seeded Random: a page is reproducible.
"""
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, zoom

HERE = Path(__file__).resolve().parent
FONTS = HERE.parent / "synth" / "_ext" / "fonts"
# two fonts with the standard (school) structure, so a morph between them is still the same
# character: a handwriting font and the Kai that Taiwanese handwriting is taught from.
# ChenYu was dropped: its stylised shapes (tiny 山 over a tilted 石) are not how people write.
FONT_A = FONTS / "Xiaolai-Regular.ttf"
FONT_B = Path("C:/Windows/Fonts/kaiu.ttf")
W, H = 1580, 2044                                   # same as the R0 scans (250 DPI)
GRID, INK = 55, (38, 72, 160)                       # R0: squared paper, blue ballpoint
SIZE, BODY = 84, 55          # character height in px: R0 headings ~70-85, body text ~1 grid cell
REF = 84                     # size the stroke templates are traced at (x2)


def thin(img: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning to a 1-px centre line (no scikit-image or OpenCV in this env)."""
    img = img.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(v.astype(int) for v in nb)
            A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            c = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if step == 0 else \
                ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            m = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if m.any():
                img[m], changed = 0, True
        if not changed:
            return img.astype(bool)


N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace(sk):
    """1-px skeleton -> pixel paths between junctions/ends (closed loops included), and lone dots."""
    P = set(zip(*np.nonzero(sk)))
    # m-adjacency: a diagonal neighbour counts only if no shared 4-neighbour links them already.
    # With plain 8-adjacency every stair step of a slanted line is a fake 3-way junction.
    nb = {p: [(p[0] + a, p[1] + b) for a, b in N8 if (p[0] + a, p[1] + b) in P
              and not (a and b and ((p[0] + a, p[1]) in P or (p[0], p[1] + b) in P))] for p in P}
    used, paths = set(), []

    def walk(a, b):
        path = [a, b]
        used.add(frozenset((a, b)))
        while len(nb[path[-1]]) == 2:
            nxt = [q for q in nb[path[-1]] if frozenset((path[-1], q)) not in used]
            if not nxt:
                break
            used.add(frozenset((path[-1], nxt[0])))
            path.append(nxt[0])
        return path

    for p in sorted(P, key=lambda p: len(nb[p]) == 2):      # ends/junctions first, then loops
        for q in nb[p]:
            if frozenset((p, q)) not in used:
                paths.append(walk(p, q))
    return paths, [p for p in P if not nb[p]], nb


def rdp(a, eps):
    """Ramer-Douglas-Peucker: keep only the corners of a path. A pen stroke is straight
    pieces and deliberate turns; the medial axis of a font stroke ripples wherever the
    stroke's width changes, and smoothing alone leaves that ripple in."""
    if len(a) < 3:
        return a
    p, q = a[0], a[-1]
    v = q - p
    L = np.hypot(*v)
    dist = np.abs(v[0] * (a - p)[:, 1] - v[1] * (a - p)[:, 0]) / L if L > 0 else np.hypot(*(a - p).T)
    i = int(dist.argmax())
    if dist[i] <= eps:
        return np.vstack([p, q])
    return np.vstack([rdp(a[:i + 1], eps)[:-1], rdp(a[i:], eps)])


def chaikin(a, k=2):
    """Corner cutting: turns the RDP polygon into a smooth curve; ends stay put."""
    for _ in range(k):
        if len(a) < 3:
            return a
        q, r = 0.75 * a[:-1] + 0.25 * a[1:], 0.25 * a[:-1] + 0.75 * a[1:]
        a = np.vstack([a[:1], np.column_stack([q, r]).reshape(-1, 2)[1:-1], a[-1:]])
    return a


def straighten(p, nb, L):
    """Replace the last L pixels before each junction by the stroke's own straight line:
    the medial axis bends toward every crossing, which shows as a kink in a pen stroke."""
    a = np.array(p, float)
    for end in (0, -1):
        if len(nb[p[end]]) < 3 or len(a) < 3 * L:
            continue
        b = a if end == 0 else a[::-1]
        d = b[L] - b[2 * L]
        b[:L] = b[L] + np.outer(np.arange(L, 0, -1), d / max(np.hypot(*d), 1e-9))
        a = b if end == 0 else b[::-1]
    return a


def strokes(font, ch, box, size):
    """Clean centre-line strokes (list of (y, x) arrays in box coordinates) of one character."""
    _, inside = sdf(font, ch, 2 * box)
    sk = thin(inside)
    paths, dots, nb = trace(sk)
    spur, L = size * 0.16, max(int(size * 0.12), 2)        # in 2x pixels
    specks = [[p] for p in dots] + [p for p in paths if len(p) < spur
                                     and len(nb[p[0]]) == 1 and len(nb[p[-1]]) == 1]
    paths = [p for p in paths if not any(p is q for q in specks)]
    for q in specks:
        for y, x in q:
            sk[y, x] = False
    near = distance_transform_edt(~sk) if sk.any() else np.full(sk.shape, np.inf)
    # a speck next to a stroke is a tapered tip the threshold cut off ("（"); alone it is a dot (：)
    out = [np.array([q[len(q) // 2]], float) for q in specks if min(near[p] for p in q) > size * 0.2]
    paths = [p for p in paths if not (len(p) < spur and (len(nb[p[0]]) == 1) != (len(nb[p[-1]]) == 1))]
    # short twigs off a junction (brush tips) are gone; now join the pieces into whole strokes
    for a in merge(paths, nb, L):
        out.append(chaikin(rdp(a, size * 0.06), 3))
    return [a / 2 for a in out]


def merge(paths, nb, L):
    """Skeleton pieces -> pen strokes. The skeleton breaks a stroke at every crossing (十 is
    four pieces); pieces meeting at a crossing that continue in a straight line are joined,
    so a stroke can later be moved as one thing without kinking where it crosses another."""
    jun = {p for p in nb if len(nb[p]) >= 3}
    parent = {p: p for p in jun}

    def find(p):
        while parent[p] != p:
            p = parent[p]
        return p
    for a in jun:                                   # a crossing is often a cluster of pixels
        for b in nb[a]:
            if b in jun:
                parent[find(a)] = find(b)
    keep = []
    for p in paths:
        if len(p) < L and p[0] in jun and p[-1] in jun:
            parent[find(p[0])] = find(p[-1])        # a stub between two junction pixels
        else:
            keep.append(p)
    arrs = [straighten(p, nb, L) for p in keep]
    ends = {}
    for i, (p, a) in enumerate(zip(keep, arrs)):
        for e, pix in ((0, p[0]), (1, p[-1])):
            if pix in jun:
                b = a if e == 0 else a[::-1]
                d = b[min(2 * L, len(b) - 1)] - b[0]
                ends.setdefault(find(pix), []).append((i, e, d / max(np.hypot(*d), 1e-9)))
    link = {}
    for es in ends.values():                        # pair the straightest continuations
        pairs = sorted((u[2] @ v[2], u[:2], v[:2]) for k, u in enumerate(es) for v in es[k + 1:]
                       if u[0] != v[0])
        for dot, u, v in pairs:
            if dot < -0.87 and u not in link and v not in link:      # within 30 degrees
                link[u], link[v] = v, u
    seen, out = set(), []
    for i in range(len(keep)):
        if i in seen:
            continue
        cur, e, back = i, 0, {i}                   # walk back to the stroke's first piece
        while (cur, e) in link and link[(cur, e)][0] not in back:
            cur, e = link[(cur, e)]
            back.add(cur)
            e = 1 - e
        a = arrs[cur] if e == 0 else arrs[cur][::-1]
        seen.add(cur)
        e = 1 - e
        while (cur, e) in link and link[(cur, e)][0] not in seen:
            cur, f = link[(cur, e)]
            seen.add(cur)
            a = np.vstack([a, arrs[cur] if f == 0 else arrs[cur][::-1]])
            e = 1 - f
        out.append(a)
    return out


def sdf(font, ch, box, clip=4):
    """(truncated signed distance, ink mask) of one character centred in a box."""
    im = Image.new("L", (box, box), 0)
    ImageDraw.Draw(im).text((box // 2, box // 2), ch, font=font, fill=255, anchor="mm")
    inside = np.asarray(im) > 127
    d = distance_transform_edt(~inside) - distance_transform_edt(inside)
    return np.clip(d, -clip, clip), inside   # truncated: far-away strokes must not erase a thin comma


def register(f, m, blurs=(6, 3)):
    """Demons registration: displacement (uy, ux) with m(x + u) ~ f(x), coarse to fine.
    This is what makes the blend a morph: strokes slide onto each other instead of one
    font fading out while the other fades in (a cross-fade is what broke 冷 into 今)."""
    n = f.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    uy, ux = np.zeros((n, n)), np.zeros((n, n))
    for blur in blurs:
        F, M = gaussian_filter(f.astype(float), blur), gaussian_filter(m.astype(float), blur)
        gy, gx = np.gradient(F)
        for _ in range(40):
            diff = map_coordinates(M, [yy + uy, xx + ux], order=1, mode="nearest") - F
            den = gx ** 2 + gy ** 2 + diff ** 2 + 1e-9
            uy = gaussian_filter(uy - diff * gy / den, 5)
            ux = gaussian_filter(ux - diff * gx / den, 5)
    return uy, ux


class Hand:
    def __init__(self, rng: random.Random, size=SIZE, blend=(0.0, 1.0)):
        self.rng, self.size, self.blend = rng, size, blend
        self.box = int(size * 1.6)
        self.fa = ImageFont.truetype(str(FONT_A), size)
        self.fb = ImageFont.truetype(str(FONT_B), size)
        # strokes are traced from a 168 px rendering whatever the writing size: a small
        # character traced small loses detail (closely packed strokes merge)
        self.fa2 = ImageFont.truetype(str(FONT_A), 2 * REF)
        self.fb2 = ImageFont.truetype(str(FONT_B), 2 * REF)
        self.slant = rng.uniform(-0.12, -0.04)      # one slant per page, like one writer
        self.pen = rng.uniform(1.6, 2.2)            # ballpoint radius in px (R0 strokes ~4 px)
        self.cache = {}

    def glyph(self, ch, t=None):
        """Alpha mask (0..1) of one freshly written character.
        Each font's character is turned ONCE into clean vector strokes; every new instance only
        moves and turns those vectors. Nothing is re-rasterised and re-thinned per instance,
        so there is no pixel noise left to read as a trembling hand."""
        n = self.box
        if ch not in self.cache:
            ia, ib = sdf(self.fa, ch, n)[1], sdf(self.fb, ch, n)[1]
            k = n / int(REF * 1.6)
            self.cache[ch] = ([a * k for a in strokes(self.fa2, ch, int(REF * 1.6), REF)],
                              [a * k for a in strokes(self.fb2, ch, int(REF * 1.6), REF)],
                              register(ia, ib))
        sa, sb, (uy, ux) = self.cache[ch]
        rng = self.rng
        t = rng.uniform(*self.blend) if t is None else t
        # the blend: take the stroke set of the nearer font and slide it the rest of the way
        # along the A->B correspondence (b(x + u) ~ a(x)); strokes are moved, never redrawn
        src, k = (sa, t) if t < 0.5 else (sb, t - 1)
        s, sq = rng.uniform(0.9, 1.08), rng.uniform(0.94, 1.06)    # size, and wider/narrower
        r = np.radians(rng.uniform(-3, 3))
        c, si = np.cos(r), np.sin(r)
        S, w = 4, (2 * self.pen + 1) * 4
        im = Image.new("L", (n * S, n * S), 0)
        dr = ImageDraw.Draw(im)
        for a in src:
            yx = a + k * np.column_stack([map_coordinates(f, a.T, order=1, mode="nearest") for f in (uy, ux)])
            yx = self.stroke(yx)
            y, x = (yx - n / 2).T
            x, y = s * sq * (c * x - si * y), s * (si * x + c * y)
            x = x - self.slant * y                            # the page's one slant
            xy = list(zip((x + n / 2) * S, (y + n / 2) * S))
            if len(xy) > 1:
                dr.line(xy, fill=255, width=int(w), joint="curve")
            for px, py in (xy[0], xy[-1]):
                dr.ellipse((px - w / 2, py - w / 2, px + w / 2, py + w / 2), fill=255)
        return np.asarray(im.resize((n, n), Image.BOX), float) / 255

    def stroke(self, a):
        """One pen stroke as this hand writes it this time: a little longer or shorter, turned
        a little, set down a little off, and bowed a little. Whole-stroke changes only, so
        the line stays as smooth as the template; this is where writers differ (stroke
        length and curvature), not in wobble along the line."""
        rng, z = self.rng, self.size
        if len(a) < 2:
            return a + [rng.gauss(0, 0.01 * z), rng.gauss(0, 0.01 * z)]
        c = a.mean(0)
        r = np.radians(rng.gauss(0, 2.5))
        k = rng.uniform(0.93, 1.07)
        R = k * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        b = (a - c) @ R.T + c + [rng.gauss(0, 0.012 * z), rng.gauss(0, 0.012 * z)]
        seg = np.hypot(*np.diff(b, axis=0).T)
        L = seg.sum()
        if L > 0.15 * z and not np.allclose(a[0], a[-1]):        # bow: none on closed loops
            s = np.concatenate([[0], np.cumsum(seg)]) / L
            v = b[-1] - b[0]
            nrm = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-9)
            b = b + np.outer(np.sin(np.pi * s) * rng.gauss(0, 0.02 * L), nrm)
        return b

    def write(self, page: np.ndarray, x, y, text, step, right=W - 90, pressure=(0.82, 1.0)):
        """Write text from (x, line-centre y), wrapping back to x; returns the (x, y) after it."""
        rng, n = self.rng, self.box
        drift, x_start = 0.0, x
        for ch in text:
            # 避頭點: closing punctuation never starts a line; it hangs at the end instead
            if x + self.size > right and ch not in "，。、；：）」』！？…":
                x, y = x_start + rng.uniform(-8, 8), y + step
            if ch == " ":
                x += self.size * 0.45
                continue
            drift = 0.85 * drift + rng.gauss(0, 1.6)            # baseline wanders, not jumps
            m = self.glyph(ch) * rng.uniform(*pressure)
            cols = np.flatnonzero(m.max(0) > 0.1)
            if not len(cols):
                continue
            # proportional: the ink starts where the pen is, as in handwriting ("（" no longer
            # floats at the right of a full-width box); vertical position stays the font's
            x0, y0 = int(x - cols[0]), int(y - n / 2 + drift)
            ys, xs = slice(max(y0, 0), min(y0 + n, H)), slice(max(x0, 0), min(x0 + n, W))
            sub = m[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0]
            page[ys, xs] = np.maximum(page[ys, xs], sub)
            x += max(cols[-1] - cols[0], self.size * 0.2) + self.size * 0.08 + rng.gauss(0, self.size * 0.03)
        return x, y


def paper(ink: np.ndarray) -> Image.Image:
    bg = np.full((H, W, 3), 255, np.uint8)
    bg[::GRID, :] = bg[:, ::GRID] = (205, 208, 212)
    a = ink[..., None]
    out = bg * (1 - a) + np.array(INK) * a
    return Image.fromarray(out.astype(np.uint8))


def demo():
    rng = random.Random(20261206)
    hand = Hand(rng)
    body = Hand(rng, BODY)
    body.slant, body.pen = hand.slant, hand.pen          # one writer on the page
    ink = np.zeros((H, W))
    # blend strip: the same character at t = 0, .25, .5, .75, 1, then three free draws
    for row, ch in enumerate("岩冷積"):
        for k, t in enumerate([0, .25, .5, .75, 1, None, None, None]):
            m = hand.glyph(ch, t)
            n = hand.box
            y0, x0 = 60 + row * 120, 60 + k * 150
            ink[y0:y0 + n, x0:x0 + n] = np.maximum(ink[y0:y0 + n, x0:x0 + n], m)
    lines = [(0, "三大類岩石："), (1, "火成岩：岩漿冷卻而成。"),
             (2, "－噴出岩（在地表快速冷卻，顆粒細）：玄武岩"),
             (2, "－侵入岩（在地下緩慢冷卻，顆粒粗）：花岡岩"),
             (1, "沉積岩：砂岩、頁岩、石灰岩；常有層理，可能含化石。"),
             (1, "變質岩：頁岩→板岩；石灰岩→大理岩。")]
    y = 520
    for level, text in lines:
        h = hand if level < 2 and text.startswith(("三", "火")) else body
        step = GRID * 2
        _, y = h.write(ink, 150 + level * 110 + rng.uniform(-10, 10), y, text, step)
        y += step + int(rng.uniform(-8, 8))
    out = HERE / "_demo_p2.jpg"
    paper(ink).save(out, quality=90)
    print(out)


def blend(fa, fb, fa2, fb2, ch, box, t):
    """Plain font blend, no hand imitated: the filled outlines of two fonts morphed at weight t
    (0 = font A, 1 = font B). Strokes are aligned first (register), then the two signed
    distance fields are slid toward each other and mixed, and the zero level is the outline.
    Done at 2x and box-filtered down for clean antialiased edges."""
    if not ("一" <= ch <= "鿿"):
        # punctuation and symbols: two fonts put them in different places and shapes too
        # far apart to align, and a half-way mix of two commas is no comma
        _, m = sdf(fa2 if t < 0.5 else fb2, ch, 2 * box)
        return m.reshape(box, 2, box, 2).mean((1, 3))
    (_, ia), (_, ib) = sdf(fa, ch, box), sdf(fb, ch, box)
    # extra coarse (12) and fine (1.5) stages: no pen imitated here, so local bending is
    # acceptable and a small stroke that is not aligned is lost at t = .5
    uy, ux = (zoom(u, 2, order=1) * 2 for u in register(ia, ib, (12, 6, 3, 1.5)))
    # wide clip here: with a narrow one, a stroke only one font has sits at -4 vs +4 and
    # averages to 0 at t = .5, a grey ghost of both
    (a, _), (b, _) = sdf(fa2, ch, 2 * box, 24), sdf(fb2, ch, 2 * box, 24)
    n = 2 * box
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    d = (1 - t) * map_coordinates(a, [yy - t * uy, xx - t * ux], order=1, mode="nearest")         + t * map_coordinates(b, [yy + (1 - t) * uy, xx + (1 - t) * ux], order=1, mode="nearest")
    return (d < 0).reshape(box, 2, box, 2).mean((1, 3))     # hard outline, 2x2 antialias


def blend_demo(size=84):
    box = int(size * 1.6)
    fa, fb = (ImageFont.truetype(str(f), size) for f in (FONT_A, FONT_B))
    fa2, fb2 = (ImageFont.truetype(str(f), 2 * size) for f in (FONT_A, FONT_B))
    ink = np.zeros((H, W))
    ts = [i / 10 for i in range(11)]
    for row, ch in enumerate("岩冷積類漿"):                  # each row: t = 0, .1, ..., 1
        for k, t in enumerate(ts):
            y0, x0 = 40 + row * 125, 10 + k * 140
            ink[y0:y0 + box, x0:x0 + box] = np.maximum(ink[y0:y0 + box, x0:x0 + box],
                                                       blend(fa, fb, fa2, fb2, ch, box, t))
    text = ["三大類岩石：", "火成岩：岩漿冷卻而成。", "－噴出岩（在地表快速冷卻，顆粒細）：玄武岩",
            "－侵入岩（在地下緩慢冷卻，顆粒粗）：花岡岩", "沉積岩：砂岩、頁岩、石灰岩；常有層理，可能含化石。",
            "變質岩：頁岩→板岩；石灰岩→大理岩。"]
    y, step, adv, cache = 740, int(size * 1.5), int(size * 1.02), {}
    for line in text:                                       # plain typesetting, one fixed t
        x = 90
        for ch in line:
            if x + adv > W - 60:
                x, y = 90, y + step
            if ch not in cache:
                cache[ch] = blend(fa, fb, fa2, fb2, ch, box, 0.5)
            y0, x0 = y - box // 2, x - (box - adv) // 2
            ink[y0:y0 + box, x0:x0 + box] = np.maximum(ink[y0:y0 + box, x0:x0 + box], cache[ch])
            x += adv
        y += step
    out = HERE / "_blend.jpg"
    Image.fromarray((255 * (1 - ink)).astype(np.uint8)).save(out, quality=92)
    print(out)


if __name__ == "__main__":
    import sys
    blend_demo() if sys.argv[1:] == ["blend"] else demo()
