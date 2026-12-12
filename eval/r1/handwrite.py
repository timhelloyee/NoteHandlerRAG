"""Handwriting-like rendering: each character is a fresh blend of two handwriting fonts.

    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/r1/handwrite.py r1 [page ...]   # R1_p01..p24.jpg
    C:/Users/user/anaconda3/envs/ragtraining/python.exe eval/r1/handwrite.py r2 [page ...]   # eval/r2/R2_p01..p24.jpg

Per character: both fonts are rasterised, turned into signed distance fields, mixed with a
random weight t (the "font blend") after aligning their strokes, then scaled,
rotated and dropped on a wobbling baseline. So the same character never comes out twice the
same, as with a real hand. Everything comes from one seeded Random: a page is reproducible.
"""
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, maximum_filter, zoom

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
TIP, STUB = 1.1, 1.5          # brush tip / crossing stub, in units of the local half stroke width
REF = 84                     # size the stroke templates are traced at (x2)
DOTS = False                 # R2 on (render_set): dots beside a stroke are kept; False keeps R1 bit for bit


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


def chaikin_corners(a, k=3, cos=0.3):
    """chaikin, but a turn sharper than ~70 degrees stays a corner: the pen stops and turns
    there (D's stem meets its bowl), and rounding it off writes D as O."""
    if len(a) < 3:
        return a
    d = np.diff(a, axis=0)
    d = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    cut = [0] + [i + 1 for i in range(len(d) - 1) if d[i] @ d[i + 1] < cos] + [len(a) - 1]
    return np.vstack([chaikin(a[i:j + 1], k)[(i > 0):] for i, j in zip(cut, cut[1:])])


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
    if DOTS:
        # a cut-off tip continues the stroke it tapered from, straight off that stroke's END
        # ("（"); any other speck is a dot of its own: 母's two dots beside the box, 灬 under 黑
        ends = []
        for p in paths:
            for e, inner in ((p[0], p[min(4, len(p) - 1)]), (p[-1], p[max(-5, -len(p))])):
                if len(nb[e]) == 1:
                    v = np.subtract(e, inner)
                    ends.append((np.array(e, float), v / max(np.hypot(*v), 1e-9)))

        def cut_tip(q):
            c = np.mean(q, axis=0)
            for e, v in ends:
                w = c - e
                r = np.hypot(*w)
                if r <= size * 0.2 and w @ v > 0.85 * r:          # within ~30 degrees of straight on
                    return True
            return False
        out = [np.array(q if len(q) == 1 else q[::max(len(q) // 4, 1)] + q[-1:], float)
               for q in specks if not cut_tip(q)]
    else:
        near = distance_transform_edt(~sk) if sk.any() else np.full(sk.shape, np.inf)
        # a speck next to a stroke is a tapered tip the threshold cut off ("（"); alone it is a dot (：)
        out = [np.array([q[len(q) // 2]], float) for q in specks if min(near[p] for p in q) > size * 0.2]
    dt = distance_transform_edt(inside)

    def tip(p):
        # a twig is a brush tip only if it stays inside the width of the stroke it sprouts
        # from; one reaching past that is a short stroke of its own (疒's dots, 學's crosses)
        j, e = (p[0], p[-1]) if len(nb[p[0]]) > 1 else (p[-1], p[0])
        return np.hypot(j[0] - e[0], j[1] - e[1]) <= TIP * dt[j]
    twigs = [p for p in paths if len(p) < spur and (len(nb[p[0]]) == 1) != (len(nb[p[-1]]) == 1)]
    if DOTS:
        # a stroke crossing another one (艹's short downstrokes) leaves a twig on each side, in a
        # straight line through the crossing: that pair is a stroke, a brush tip never has a twin
        def ray(p):
            j, e = (p[0], p[-1]) if len(nb[p[0]]) > 1 else (p[-1], p[0])
            v = np.subtract(e, j)
            return np.array(j, float), v / max(np.hypot(*v), 1e-9)
        rays = [ray(p) for p in twigs]
        crossing = {i for i, (j, v) in enumerate(rays) for k, (j2, v2) in enumerate(rays)
                    if k != i and v @ v2 < -0.85 and np.hypot(*(j - j2)) <= L}
        twigs = [p for i, p in enumerate(twigs) if i not in crossing]
    paths = [p for p in paths if not (any(p is q for q in twigs) and tip(p))]
    # brush tips are gone; now join the pieces into whole strokes
    for a in merge(paths, nb, L, dt):
        out.append(chaikin_corners(rdp(a, size * 0.06), 3))
    return [a / 2 for a in out]


def merge(paths, nb, L, dt):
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
        # a piece between two junction pixels within one stroke width: one crossing, not a stroke
        if len(p) < L and p[0] in jun and p[-1] in jun and len(p) <= STUB * max(dt[p[0]], dt[p[-1]]):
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
    # Latin sits on a shared baseline (p and g hang below it); centring each letter on its own
    # ink lifts p level with m. CJK stays centred: its box is the em square anyway
    y, anchor = (box // 2 + int(0.38 * font.size), "ms") if ch.isascii() else (box // 2, "mm")
    ImageDraw.Draw(im).text((box // 2, y), ch, font=font, fill=255, anchor=anchor)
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


_TEMPLATES = {}
KAI_ONLY = "0"  # Xiaolai slashes its zero (reads as Ø)
MESSY = 1.0     # 0 = the font's strokes exactly, 1 = R1, 2 = every variation twice as large


def wob(x, c=0.0, cap=False):
    """A random variation x around c, scaled by MESSY. Untouched at 1 so R1 renders bit for bit.
    cap: grows no further than R1's (MESSY 1) level. A stroke turned or set off on its own,
    unlike its neighbours, is what no hand does: parallel strokes stay parallel however fast
    one writes. Messier writing is the whole character's size, slant and place, and the length
    and curve of each stroke."""
    m = min(MESSY, 1) if cap else MESSY
    return x if m == 1 else c + m * (x - c)


_ATT = {}


def attachments(strokes, tol):
    """Where a stroke starts or ends on another one: (i, end, j, k, t) = stroke i's end lies on
    stroke j, t of the way along its segment k."""
    out = []
    for i, a in enumerate(strokes):
        for e in (0, -1) if len(a) > 1 else ():
            best = None
            for j, b in enumerate(strokes):
                if j == i or len(b) < 2:
                    continue
                d = b[1:] - b[:-1]
                t = np.clip(((a[e] - b[:-1]) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
                dist = np.hypot(*(b[:-1] + t[:, None] * d - a[e]).T)
                q = int(dist.argmin())
                if dist[q] < tol and (best is None or dist[q] < best[0]):
                    best = (dist[q], j, q, t[q])
            if best:
                out.append((i, e) + best[1:])
    return out


def snap(ys, att):
    """Put each attached end back on its stroke after both were moved: a writer starts the next
    stroke where the last one is, so joints never open or overshoot. The shift fades to nothing
    along the stroke, so the line stays smooth and its other end stays put."""
    ys = list(ys)
    # a few rounds: a stroke can be snapped onto one that is itself snapped later (m's first
    # arch onto the second, the second onto the middle leg)
    for _ in range(4):
        for i, e, j, q, t in att:
            a, b = ys[i], ys[j]
            d = (1 - t) * b[q] + t * b[q + 1] - a[e]
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
            s = s / max(s[-1], 1e-9)
            ys[i] = a + np.outer(1 - s if e == 0 else s, d)
    return ys


class Hand:
    def __init__(self, rng: random.Random, size=SIZE, blend=(0.0, 1.0)):
        self.rng, self.size, self.blend = rng, size, blend
        # key set: every character draws from its own stream (key, index), and line breaks from
        # another, so changing MESSY or the size never reshuffles what the next character gets
        self.key, self.n, self.lines = None, 0, None
        self.box = int(size * 1.6)
        self.fa = ImageFont.truetype(str(FONT_A), size)
        self.fb = ImageFont.truetype(str(FONT_B), size)
        # strokes are traced from a 168 px rendering whatever the writing size: a small
        # character traced small loses detail (closely packed strokes merge)
        self.fa2 = ImageFont.truetype(str(FONT_A), 2 * REF)
        self.fb2 = ImageFont.truetype(str(FONT_B), 2 * REF)
        self.slant = rng.uniform(-0.12, -0.04)      # one slant per page, like one writer
        self.pen = rng.uniform(1.6, 2.2)            # ballpoint radius in px (R0 strokes ~4 px)
        self.cache = _TEMPLATES.setdefault((size, DOTS), {})   # templates use no rng: safe to share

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
            sa, sb, u = self.cache[ch]
            la, lb = (sum(np.hypot(*np.diff(a, axis=0).T).sum() for a in f) for f in (sa, sb))
            if min(la, lb) < 0.25 * max(la, lb):
                # one outline traced to specks (Kai's hairline ／): write the other font's
                good = sa if la > lb else sb
                self.cache[ch] = (good, good, (np.zeros_like(u[0]), np.zeros_like(u[1])))
        sa, sb, (uy, ux) = self.cache[ch]
        rng = self.rng
        t = rng.uniform(*self.blend) if t is None else t
        # the blend: take the stroke set of the nearer font and slide it the rest of the way
        # along the A->B correspondence (b(x + u) ~ a(x)); strokes are moved, never redrawn
        # Latin is Xiaolai's alone: Kai's is a serif type face, and any share of it prints, not writes
        latin = ch.isascii() and ch.isalnum()
        src, k = (sb, t - 1) if ch in KAI_ONLY or (t >= 0.5 and not latin) else (sa, 0 if latin else t)
        font_a = src is sa
        if self.key and ch in "gjpqy":
            # Xiaolai's descenders barely clear the line, and p reads as D: a hand drops them twice as far
            T = int(REF * 1.6)
            base = (T + int(0.38 * 2 * REF)) / 2 * n / T          # the baseline sdf() writes on
            src = [np.column_stack([np.where(a[:, 0] > base, 2 * a[:, 0] - base, a[:, 0]), a[:, 1]])
                   for a in src]
        s, sq = wob(rng.uniform(0.9, 1.08), 0.99), wob(rng.uniform(0.94, 1.06), 1)   # size, wider/narrower
        r = np.radians(wob(rng.uniform(-3, 3)))
        c, si = np.cos(r), np.sin(r)
        S, w = 4, (2 * self.pen + 1) * 4
        im = Image.new("L", (n * S, n * S), 0)
        dr = ImageDraw.Draw(im)
        ys = [self.stroke(a + k * np.column_stack([map_coordinates(f, a.T, order=1, mode="nearest")
                                                   for f in (uy, ux)])) for a in src]
        if self.key:              # R1 (no key) keeps its loose joints, bit for bit
            att = _ATT.setdefault((n, ch, font_a, DOTS), attachments(src, 0.04 * self.size))
            ys = snap(ys, att)
        for yx in ys:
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
            return a + [wob(rng.gauss(0, 0.01 * z), cap=True), wob(rng.gauss(0, 0.01 * z), cap=True)]
        c = a.mean(0)
        r = np.radians(wob(rng.gauss(0, 2.5), cap=True))
        k = wob(rng.uniform(0.93, 1.07), 1)
        R = k * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        b = (a - c) @ R.T + c + [wob(rng.gauss(0, 0.012 * z), cap=True), wob(rng.gauss(0, 0.012 * z), cap=True)]
        seg = np.hypot(*np.diff(b, axis=0).T)
        L = seg.sum()
        bowed = L > 0.15 * z and not np.allclose(a[0], a[-1])     # bow: none on closed loops
        if bowed or self.key:              # with streams always drawn: L moves with MESSY
            g = rng.gauss(0, 0.02 * L)
        if bowed:
            s = np.concatenate([[0], np.cumsum(seg)]) / L
            v = b[-1] - b[0]
            nrm = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-9)
            b = b + np.outer(np.sin(np.pi * s) * wob(g), nrm)
        return b

    def write(self, page: np.ndarray, x, y, text, step, right=W - 90, pressure=(0.82, 1.0)):
        """Write text from (x, line-centre y), wrapping back to x; returns the (x, y) after it."""
        rng, n = self.rng, self.box
        lr = self.lines or rng
        drift, x_start = 0.0, x
        x_line, tilt = x, wob(lr.gauss(0, 0.012))           # each line on its own slight slope
        # a run of Latin letters, digits and their signs ("420", "ppm", "6.5°C") is one word: never split
        runs = {m.start(): m.end() - m.start() for m in re.finditer(r"[A-Za-z0-9.%°/+\-]+", text)}
        inside = {i for s, L in runs.items() for i in range(s + 1, s + L)}
        for i, ch in enumerate(text):
            if self.key:
                self.rng = rng = random.Random(f"{self.key}:{self.n}")
                self.n += 1
            need = self.size * 0.55 * runs[i] if i in runs else self.size
            # 避頭點: closing punctuation never starts a line; it hangs at the end instead
            if i not in inside and x + need > right and ch not in "，。、；：）」』！？…":
                x, y = x_start + wob(lr.uniform(-8, 8)), y + step
                x_line, tilt = x, wob(lr.gauss(0, 0.012))
            if ch in " 　":
                x += self.size * (0.45 if ch == " " else 0.9)
                continue
            drift = 0.85 * drift + wob(rng.gauss(0, 1.6))            # baseline wanders, not jumps
            m = self.glyph(ch) * rng.uniform(*pressure)
            cols = np.flatnonzero(m.max(0) > 0.1)
            if not len(cols):
                continue
            # proportional: the ink starts where the pen is, as in handwriting ("（" no longer
            # floats at the right of a full-width box); vertical position stays the font's
            x0, y0 = int(x - cols[0]), int(y - n / 2 + drift + tilt * (x - x_line))
            ys, xs = slice(max(y0, 0), min(y0 + n, H)), slice(max(x0, 0), min(x0 + n, W))
            sub = m[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0]
            page[ys, xs] = np.maximum(page[ys, xs], sub)
            x += max(cols[-1] - cols[0], self.size * 0.2) + self.size * 0.08 + wob(rng.gauss(0, self.size * 0.03), cap=i + 1 in inside)   # letters of a word stay together
        return x, y


def paper(ink: np.ndarray) -> Image.Image:
    bg = np.full((H, W, 3), 255, np.uint8)
    bg[::GRID, :] = bg[:, ::GRID] = (205, 208, 212)
    a = ink[..., None]
    out = bg * (1 - a) + np.array(INK) * a
    return Image.fromarray(out.astype(np.uint8))


def parse_diagram(spec: str):
    """【圖】 block in the R0 format -> (nodes, edges). Nodes are the 「」 names before the first
    arrow line, edges are lines like '- A → B，箭頭寫「label」'."""
    head = spec.split("\n- ")[0]
    nodes = re.findall(r"「([^」]+)」", head)
    edges = [(a.strip(), b.strip(), lab) for a, b, lab in
             re.findall(r"^- *([^→\n]+?) *→ *([^，,\n]+?)[，,] *箭頭寫「([^」]*)」", spec, re.M)]
    for a, b, _ in edges:
        for v in (a, b):
            if v not in nodes:
                nodes.append(v)
    return nodes, edges


def _cross(p, q, r, s):
    d = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return d(p, q, r) * d(p, q, s) < 0 and d(r, s, p) * d(r, s, q) < 0


def layout(nodes, edges, area, rng, size):
    """Nodes on a loose ring inside area=(x0, y0, x1, y1), in the order with the fewest
    crossing arrows (ties: shortest arrows), as one would arrange a cycle by hand. A hub
    (linked to every other node, e.g. 大氣 in the carbon cycle) goes in the middle instead."""
    nb = {k: {b if a == k else a for a, b, _ in edges if k in (a, b)} for k in nodes}
    hub = [k for k in nodes if len(nodes) >= 5 and len(nb[k]) == len(nodes) - 1][:1]
    on_ring = [k for k in nodes if k not in hub]
    # area is the whole box for the figure: inset by the loops' half sizes so every loop fits
    half = {k: np.array([len(k) * size * 0.5 + 65, size * 1.1 + 15]) for k in nodes}
    lo, hi = np.array(area[:2], float), np.array(area[2:], float)
    inset = np.max([half[k] for k in on_ring], axis=0)
    x0, y0 = lo + inset
    x1, y1 = hi - inset
    c, r = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([(x1 - x0) / 2, (y1 - y0) / 2])
    n = len(on_ring)
    # with a hub in the middle, turn the ring half a step so no node sits level with the hub's
    # wide loop
    start = -np.pi / 2 + (np.pi / n if hub else 0)
    u = [np.array([np.cos(a), np.sin(a)]) for a in start + 2 * np.pi * np.arange(n) / n]
    # around a hub, out to the corners of the box: on the ellipse they would crowd the hub
    ring = [c + r * (v / np.abs(v).max() if hub else v) for v in u]
    best = None
    for perm in itertools.permutations(range(1, n)):     # node 0 fixed at the top
        pos = dict(zip(on_ring, [ring[0]] + [ring[k] for k in perm]), **{h: c for h in hub})
        seg = [(pos[a], pos[b]) for a, b, _ in edges]
        x = sum(_cross(*seg[i], *seg[k]) for i in range(len(seg)) for k in range(i + 1, len(seg))
                if not {id(v) for v in seg[i]} & {id(v) for v in seg[k]})
        cost = (x, sum(np.hypot(*(p - q)) for p, q in seg))
        if best is None or cost < best[0]:
            best = (cost, pos)
    jit = lambda: np.array([rng.uniform(-0.18, 0.18) * r[0], rng.uniform(-0.18, 0.18) * r[1]])
    def gap(pos):              # the narrowest clearance between two loops' boxes
        return min(np.max(np.abs(pos[a] - pos[b]) - half[a] - half[b])
                   for a, b in itertools.combinations(pos, 2))
    # loose, but never two loops jammed together: of a few draws keep the most spread out
    draws = [{k: np.clip(v + jit(), lo + half[k], hi - half[k]) for k, v in best[1].items()}
             for _ in range(12)]
    return max(draws, key=gap), c


def stamp(hand, text):
    """Write text once on scratch paper and return the inked patch (cropped to the ink), so it
    can be placed by its real size rather than an estimate."""
    tmp = np.zeros((hand.box * 2, W))
    hand.write(tmp, 20, hand.box, text, 0, right=W)
    ys, xs = np.nonzero(tmp > 0.05)
    return tmp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def box_dist(curve, x, y, w, h):
    """Shortest distance from a polyline's points to a box."""
    dx = np.maximum(np.maximum(x - curve[:, 0], curve[:, 0] - (x + w)), 0)
    dy = np.maximum(np.maximum(y - curve[:, 1], curve[:, 1] - (y + h)), 0)
    return np.hypot(dx, dy).min()


def paste(ink, patch, x, y):
    """Put a patch with its top-left at (x, y), clipped to the page."""
    h, w = patch.shape
    x, y = int(round(x)), int(round(y))
    ys, xs = slice(max(y, 0), min(y + h, H)), slice(max(x, 0), min(x + w, W))
    np.maximum(ink[ys, xs], patch[ys.start - y:ys.stop - y, xs.start - x:xs.stop - x], out=ink[ys, xs])


def draw_diagram(ink, hand, small, spec, area, rng=None):
    """Hand-drawn diagram: a loose ellipse round each node, a bowed arrow with an open V head
    for each edge, its label written beside the arrow. Every line is one smooth pen stroke:
    the same no-wobble rule as the characters."""
    rng, pen = rng or hand.rng, hand.pen
    nodes, edges = parse_diagram(spec)
    pos, centre = layout(nodes, edges, area, rng, hand.size)
    S = 2                                                  # lines drawn at 2x, then box-filtered
    im = Image.new("L", (W * S, H * S), 0)
    dr = ImageDraw.Draw(im)
    w = int((2 * pen + 1) * S)

    def line(pts):
        pts = [(x * S, y * S) for x, y in pts]
        dr.line(pts, fill=255, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):
            dr.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255)

    shape = {}
    for name, (cx, cy) in pos.items():
        p = stamp(hand, name)
        rx = p.shape[1] / 2 + rng.uniform(40, 65)
        ry = hand.size * rng.uniform(0.8, 1.1)
        # a long loop tilts less, or its ends cut through the first and last characters
        rot, a0 = rng.uniform(-1, 1) * min(0.3, 0.35 * ry / rx), rng.uniform(0, 2 * np.pi)
        over = rng.uniform(-0.12, 0.5)                     # runs past the start, or stops just short
        ph, k = rng.uniform(0, 2 * np.pi), rng.uniform(0.04, 0.11)
        ph3, k3 = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.04)
        th = np.linspace(a0, a0 + 2 * np.pi + over, 120)
        # smooth low harmonics only (a lopsided loop, never a wobbly one); spirals out a little
        rr = 1 + k * np.cos(2 * th + ph) + k3 * np.cos(3 * th + ph3) + rng.uniform(0.02, 0.08) * (th - a0) / (2 * np.pi)
        ex, ey = rx * rr * np.cos(th), ry * rr * np.sin(th)
        line(list(zip(cx + ex * np.cos(rot) - ey * np.sin(rot), cy + ex * np.sin(rot) + ey * np.cos(rot))))
        shape[name] = (np.array([cx, cy]), rx * 1.04, ry * 1.04)
        paste(ink, p, cx - p.shape[1] / 2 + rng.uniform(-10, 10), cy - p.shape[0] / 2 + rng.uniform(-9, 9))

    def rim(name, toward, gap):
        c, rx, ry = shape[name]
        d = toward - c
        return c + d / np.hypot(d[0] / rx, d[1] / ry) + gap * d / np.hypot(*d)

    labels, bad = [], []
    for a, b, lab in edges:
        pa, pb = shape[a][0], shape[b][0]
        mid, v = (pa + pb) / 2, pb - pa
        nrm = np.array([-v[1], v[0]]) / np.hypot(*v)
        off = np.hypot(*(mid - centre))
        if any(e[:2] == (b, a) for e in edges):
            # there and back: v is reversed for the other arrow, so nrm is too and the two bow
            # to opposite sides; flipping both outward would lay one on top of the other
            bow = rng.uniform(0.12, 0.22)
        else:
            if nrm @ (mid - centre) < 0:
                nrm = -nrm                                 # bow away from the middle of the figure
            bow = rng.uniform(0.07, 0.26) if off > 0.3 * np.hypot(*v) else rng.uniform(0.0, 0.09)
        ctrl = mid + nrm * bow * np.hypot(*v) + v * rng.uniform(-0.15, 0.15)   # bend off-centre
        p0, p2 = rim(a, ctrl, rng.uniform(-3, 18)), rim(b, ctrl, rng.uniform(3, 20))
        t = np.linspace(0, 1, 60)[:, None]
        curve = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * ctrl + t ** 2 * p2
        line(curve)
        for nm, (c, rx, ry) in shape.items():         # an arrow through a loop reads as going there
            if nm not in (a, b) and ((((curve - c) / (rx, ry)) ** 2).sum(1)).min() < 1:
                bad.append(f"arrow {a}→{b} runs through 「{nm}」")
        tip, back = curve[-1], curve[-1] - curve[-6]
        back = -back / np.hypot(*back)
        R = lambda g: np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]])
        wing = lambda s: tip + rng.uniform(18, 34) * R(s * np.radians(rng.uniform(18, 38))) @ back
        line([wing(1), tip, wing(-1)])                     # open V, one stroke, wings unequal
        labels.append((lab, curve, nrm))
    np.maximum(ink, np.asarray(im.resize((W, H), Image.BOX), float) / 255, out=ink)
    # labels last, each where it covers the least ink: beside its arrow, outside first
    curves = [c for _, c, _ in labels]
    for lab, curve, nrm in labels:
        flat = stamp(small, lab)
        near = maximum_filter(ink > 0.3, size=13)          # keep about 6 px clear of every line
        best = None
        # beside the arrow (either side), or straight left/right/above/below it: a long label on
        # a short slanted arrow often only fits where the arrow's normal does not point
        dirs = [(nrm, 0), (-nrm, 30)] + [(np.array(v, float), 45) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        for along in (False, True):                 # flat, or turned along the arrow as R0 did
            for (n, pen), d in itertools.product(dirs[:2] if along else dirs, (12, 30, 55, 85, 120)):
                for at in range(10, 51, 4):
                    if along:
                        tx, ty = curve[at + 1] - curve[at - 1]
                        ang = np.degrees(np.arctan2(-ty, tx))
                        ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
                        p = np.asarray(Image.fromarray((flat * 255).astype(np.uint8)).rotate(
                            ang, expand=True, resample=Image.BICUBIC), float) / 255
                        ext = flat.shape[0] / 2
                    else:
                        p = flat
                        ext = abs(n[0]) * p.shape[1] / 2 + abs(n[1]) * p.shape[0] / 2
                    h, w = p.shape
                    c = curve[at] + n * (d + ext)
                    x, y = int(c[0] - w / 2), int(c[1] - h / 2)
                    # never up among the written lines: a label there reads as part of the text
                    if x < 40 or y < max(40, area[1]) or x + w > W - 40 or y + h > H - 40:
                        continue
                    cover = (ink[y:y + h, x:x + w] * (p > 0.05)).sum()                         + ink[max(y - 8, 0):y + h + 8, max(x - 8, 0):x + w + 8].sum() * 0.2
                    # the label must read as its own arrow's: its ink clearly nearer to that
                    # arrow than to any other, or the gold (edge -> label) is not on the page
                    pts = np.argwhere(p > 0.3)[::7][:, ::-1] + (x, y)
                    # mean over the label's ink of the distance to the arrow: a long label with
                    # one end touching its arrow can still sit mostly beside another one
                    dist = lambda cv: np.sqrt(((cv[::2, None, :] - pts[None]) ** 2).sum(-1)).min(0).mean()
                    own = dist(curve)
                    other = min((dist(o) for o in curves if o is not curve), default=1e9)
                    ok = own < 0.6 * other
                    hits = (near[y:y + h, x:x + w] & (p > 0.3)).sum()   # writing over or onto a line
                    cost = (not ok) * 1e6 + (hits > 0) * 1e5 + cover + pen + d * 0.5 + along * 40
                    if best is None or cost < best[0]:
                        best = (cost, x, y, p, ok)
        if best[0] >= 1e5:
            bad.append(f"label 「{lab}」 crosses a line or is not clearly its own arrow's")
        paste(ink, best[3], best[1], best[2])
    return bad


R0_P2_DIAGRAM = """畫 4 個方框：「岩漿」「火成岩」「沉積岩」「變質岩」，另外畫一個小方框「沉積物」。
- 岩漿 → 火成岩，箭頭寫「冷卻凝固」
- 火成岩 → 沉積物，箭頭寫「風化、侵蝕、搬運、堆積」
- 沉積物 → 沉積岩，箭頭寫「壓密、膠結」
- 沉積岩 → 變質岩，箭頭寫「高溫高壓」
- 火成岩 → 變質岩，箭頭寫「高溫高壓」
- 變質岩 → 岩漿，箭頭寫「熔融」
- 變質岩 → 沉積物，箭頭寫「風化、侵蝕、搬運、堆積」"""


def demo():
    """R0 page 2 (already seen content) as a test of text and diagram; no R1 content."""
    rng = random.Random(20261206)
    hand = Hand(rng)
    body = Hand(rng, BODY)
    small = Hand(rng, 48)
    for h in (body, small):
        h.slant, h.pen = hand.slant, hand.pen             # one writer on the page
    ink = np.zeros((H, W))
    lines = [(0, "三大類岩石："), (1, "火成岩：岩漿冷卻而成。"),
             (2, "－噴出岩（在地表快速冷卻，顆粒細）：玄武岩"),
             (2, "－侵入岩（在地下緩慢冷卻，顆粒粗）：花岡岩"),
             (1, "沉積岩：砂岩、頁岩、石灰岩；常有層理，可能含化石。"),
             (1, "變質岩：頁岩→板岩；石灰岩→大理岩。")]
    y = 90
    for level, text in lines:
        h = hand if level < 2 and text.startswith(("三", "火")) else body
        step = GRID * 2
        _, y = h.write(ink, 150 + level * 110 + rng.uniform(-10, 10), y, text, step)
        y += step + int(rng.uniform(-8, 8))
    draw_diagram(ink, body, small, R0_P2_DIAGRAM, (110, 900, 1270, 1720))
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


# --- R1 pages ------------------------------------------------------------------------
SEED = 20261206
_w = random.Random(SEED)
SLANT, PEN = _w.uniform(-0.12, -0.04), _w.uniform(1.6, 2.2)   # one writer for all 24 pages


def parse_notes(path):
    """筆記稿.md -> {page: (title, [(kind, indent, text)])}, kind head / body / fig (the spec)."""
    pages = {}
    text = path.read_text(encoding="utf-8")
    for m in re.finditer(r"^## 第 (\d+) 頁　(.+?)\n(.*?)(?=^## 第 |\Z)", text, re.S | re.M):
        items, fig = [], None
        for ln in m.group(3).splitlines():
            if ln.strip() == "【圖】":
                fig = []
            elif ln.strip() == "【/圖】":
                items.append(("fig", 0, "\n".join(fig)))
                fig = None
            elif fig is not None:
                fig.append(ln)
            elif ln.startswith("### "):
                items.append(("head", 0, ln[4:].strip()))
            elif ln.strip():
                items.append(("body", (len(ln) - len(ln.lstrip(" "))) // 2, ln.strip()))
        pages[int(m.group(1))] = (f"第 {m.group(1)} 頁　{m.group(2).strip()}", items)
    return pages


def render_page(n, title, items, seed=SEED, size=BODY, streams=False):
    """One page: title, headings and body in order, the diagram (if any) under the text.
    Line spacing is the widest of a few that fits the page, decided by writing it out.
    size is the body text height; headings, labels and line spacing scale with it.
    streams=False is R1's single random stream; True gives each character its own (see Hand)."""
    k = size / BODY
    for step in (round(110 * k), round(96 * k), round(83 * k), round(72 * k)):
        rng = random.Random(f"{seed}:{n}:page") if streams else random.Random(seed + n)
        big, body, small = Hand(rng, round(SIZE * k)), Hand(rng, size), Hand(rng, round(48 * k))
        for name, h in (("big", big), ("body", body), ("small", small)):
            h.slant, h.pen = SLANT, PEN
            if streams:
                h.key = f"{seed}:{n}:{name}"
                h.lines = random.Random(h.key + ":lines")
        ink = np.zeros((H, W))
        _, y = big.write(ink, 120 + wob(rng.uniform(-10, 10)), 100, title, step)
        y += step + 10
        fig = None
        for kind, level, text in items:
            if kind == "fig":
                fig = text
                continue
            _, y = (big if kind == "head" else body).write(ink, 150 + level * 90 + wob(rng.uniform(-8, 8)), y, text, step)
            y += step + wob(rng.uniform(-6, 6))
        last = y - step + 40                               # bottom of the last written line
        if last < H - 70 and (fig is None or H - 80 - last >= 640):
            break
    else:
        raise ValueError(f"page {n} does not fit")
    if fig:
        # a layout where some label has no clean place is drawn again from the next draw
        tries, frng = [], random.Random(f"{seed}:{n}:fig") if streams else None
        for _ in range(10):
            out = ink.copy()
            tries.append((draw_diagram(out, body, small, fig, (130, last + 40, W - 130, H - 80), frng), out))
            if not tries[-1][0]:
                break
        bad, ink = min(tries, key=lambda t: len(t[0]))
        for msg in bad:
            print("warning:", msg)
    return paper(ink), step


def render_r1(pages=None):
    notes = parse_notes(HERE / "筆記稿.md")
    for n in pages or sorted(notes):
        img, step = render_page(n, *notes[n])
        out = HERE / f"R1_p{n:02d}.jpg"
        img.save(out, quality=90)
        print(out.name, "line step", step)


def render_set(messy, size, pages=None, seed=SEED, src=HERE / "筆記稿.md", out=None, prefix="p"):
    """The note pages at one setting, into their own folder: JPGs, one PDF, and params.json."""
    global MESSY, DOTS
    MESSY, DOTS = messy, True
    notes = parse_notes(src)
    out = out or HERE / f"_m{messy:g}_b{size}"
    out.mkdir(exist_ok=True)
    imgs = []
    for n in pages or sorted(notes):
        img, step = render_page(n, *notes[n], seed=seed, size=size, streams=True)
        img.save(out / f"{prefix}{n:02d}.jpg", quality=90)
        imgs.append(img)
        print(out.name, f"{prefix}{n:02d}", "line step", step)
    imgs[0].save(out / "notes.pdf", save_all=True, append_images=imgs[1:], resolution=250)
    (out / "params.json").write_text(json.dumps(
        {"messy": messy, "size": size, "seed": seed, "pages": pages or sorted(notes)}), encoding="utf-8")


def check():
    """MESSY must be a single variable: the same character draws the same random numbers at
    every level, and level 0 is the template whatever the stream."""
    global MESSY
    after = {}
    for MESSY in (0.0, 1.0, 2.0):
        hd = Hand(random.Random(0), BODY)
        hd.key, after[MESSY] = "t", []
        for i, ch in enumerate("瘤學DNA280ppm"):
            hd.rng = random.Random(f"t:{i}")
            hd.glyph(ch)
            after[MESSY].append(hd.rng.random())
    assert after[0.0] == after[1.0] == after[2.0], "draw count depends on MESSY"
    MESSY = 0.0
    hd = Hand(random.Random(0), BODY)
    hd.key = "t"
    a, hd.rng = hd.glyph("瘤", 0.0), random.Random("x")
    assert np.array_equal(a, hd.glyph("瘤", 0.0)), "MESSY 0 is not the template"
    MESSY = 2.0                     # joints stay closed however messy (m read as "rn")
    for ch in "m在地pk":
        hd.glyph(ch, 0.0)
        src = hd.cache[ch][0]
        att = attachments(src, 0.04 * BODY)
        hd.rng = random.Random(ch)
        ys = snap([hd.stroke(a) for a in src], att)
        for i, e, j, q, t in att:
            gap = np.hypot(*((1 - t) * ys[j][q] + t * ys[j][q + 1] - ys[i][e]))
            assert gap < 0.5, f"{ch}: stroke {i} ends {gap:.1f} px off stroke {j}"
    MESSY = 1.0
    print("ok")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["blend"]:
        blend_demo()
    elif sys.argv[1:2] == ["r1"]:          # R1's pages exactly as frozen (single stream, MESSY 1, size 55)
        render_r1([int(a) for a in sys.argv[2:]])
    elif sys.argv[1:2] == ["render"]:      # render MESSY SIZE [page ...]
        render_set(float(sys.argv[2]), int(sys.argv[3]), [int(a) for a in sys.argv[4:]])
    elif sys.argv[1:2] == ["r2"]:          # R2's pages (R2設計 §4): MESSY 1.5, size 42, seed 20261213 -> eval/r2/R2_pNN.jpg
        render_set(1.5, 42, [int(a) for a in sys.argv[2:]], seed=20261213,
                   src=HERE.parent / "r2" / "筆記稿.md", out=HERE.parent / "r2", prefix="R2_p")
    elif sys.argv[1:2] == ["check"]:
        check()
    else:
        demo()
