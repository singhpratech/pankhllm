"""Draw the README artwork from the recorded benchmark numbers.

    pip install fonttools
    python3 site/readme/build.py ZalandoSansExpanded[wght].ttf ZalandoSans[wdth,wght].ttf [decisions.jsonl]

Both fonts are in github.com/google/fonts (OFL). Text becomes outlines, so the SVGs need no font.
The numbers come from docs/BENCHMARK-DECISIONS.md: change them only with a run behind them.
"""
import json, math, pathlib, random, sys
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

QUESTIONS, DECIDED = 2000, 1219      # held-out templates: decided with no LLM, 0 wrong
LLM_MS, OWN_MS = 1743, 4             # same 14 held-out questions, median end to end

OUT = pathlib.Path(__file__).parent
# From the wing of an Indian roller: ultramarine, turquoise, and the dusky rose of its breast.
ULTRAMARINE, TURQUOISE, FOLDED, PALE = "#1c2fc2", "#7deaf5", "#5a6df0", "#eef2ff"
THEMES = {
    "light": dict(ink="#101638", soft="#565d80", own="#1c2fc2", llm="#c792a4"),
    "dark": dict(ink="#eef2ff", soft="#a3abd0", own="#7deaf5", llm="#a9788c"),
}


class Face:
    def __init__(self, path, **axes):
        self.font = instantiateVariableFont(TTFont(path), axes)
        self.glyphs, self.cmap = self.font.getGlyphSet(), self.font.getBestCmap()
        self.em = self.font["head"].unitsPerEm

    def text(self, s, x, y, size, fill, anchor="start", track=0.0):
        k = size / self.em
        width = sum(self.glyphs[self.cmap[ord(c)]].width * k + track for c in s) - track
        x -= {"start": 0, "middle": width / 2, "end": width}[anchor]
        pen = SVGPathPen(self.glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for c in s:
            g = self.glyphs[self.cmap[ord(c)]]
            g.draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
            x += g.width * k + track
        return f'<path fill="{fill}" d="{pen.getCommands()}"/>'


def svg(name, w, h, label, body, style=""):
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{label}">{style}{body}</svg>\n')


def bezier(p, t):
    a, b, c, d = p
    u = 1 - t
    return tuple(u**3 * a[i] + 3 * u * u * t * b[i] + 3 * u * t * t * c[i] + t**3 * d[i] for i in (0, 1))


def wing():
    """Barbs (x1, y1, x2, y2, reach along the feather, feather position, root), exactly QUESTIONS of them."""
    arm = [(556, 322), (572, 168), (680, 78), (826, 82)]
    tiers = [(0.03, 0.20, 26), (0.235, 0.47, 22), (0.505, 1.0, 19)]

    def barbs(step):
        out = []
        for r0, r1, n in tiers:
            for i in range(n):
                t = i / (n - 1)
                bx, by = bezier(arm, t)
                ang = math.radians(80 - 84 * t**1.1)
                length = 128 + 236 * t**0.9
                a, b = r0 * length, r1 * length
                half = 2.6 + (4.2 + 5.6 * t) * (0.65 + r1 * 0.8)
                for j in range(int((b - a) / step)):
                    r = a + j * step
                    f = (r - a) / (b - a)
                    reach = half * min(1, 0.55 + 2.2 * f) * math.sqrt(max(0.05, 1 - f**3.2))
                    bend = ang + 0.16 * (r / length) ** 2       # feathers curve back at the tip
                    x, y = bx + r * math.cos(bend), by + r * math.sin(bend)
                    for side in (-1, 1):
                        d = bend + side * math.radians(38)
                        out.append((x, y, x + reach * math.cos(d), y + reach * math.sin(d), r / length, t, (bx, by)))
        return out

    lo, hi = 1.0, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if len(barbs(mid)) >= QUESTIONS else (lo, mid)
    marks = barbs(lo)
    random.Random(7).shuffle(marks)
    return marks[:QUESTIONS]


def coloured_wing():
    """The barbs, decided first. Which are bright follows the bird's bands; how many is the measured count."""
    rng, marks = random.Random(3), wing()
    marks.sort(key=lambda m: math.cos((m[4] - 0.36) * 2 * math.pi * 1.28) + rng.gauss(0, 0.33), reverse=True)
    assert len(marks) == QUESTIONS
    return marks


def banner(display, text):
    marks = coloured_wing()
    d = lambda ms: "".join(f"M{a:.1f} {b:.1f}L{c:.1f} {e:.1f}" for a, b, c, e, *_ in ms)
    # One group per feather line, so the whole wing can wave from its roots. Tips swing furthest.
    lines = {}
    for i, m in enumerate(marks):
        lines.setdefault((round(m[5], 4), m[6]), ([], []))[i >= DECIDED].append(m)
    body = f'<rect width="1200" height="480" rx="12" fill="{ULTRAMARINE}"/><g fill="none" stroke-width="2.5" stroke-linecap="round">'
    for (t, (x, y)), (own, llm) in sorted(lines.items()):
        body += (f'<g class="f" style="transform-origin:{x:.0f}px {y:.0f}px;--a:{1.2 + 3.6 * t:.2f}deg;animation-delay:{-7 + 2.6 * t:.2f}s">'
                 f'<path stroke="{FOLDED}" d="{d(llm)}"/><path stroke="{TURQUOISE}" d="{d(own)}"/></g>')
    style = ("<style>.f{animation:wave 3.4s ease-in-out infinite alternate}"
             "@keyframes wave{from{transform:rotate(calc(var(--a)*-.55))}to{transform:rotate(var(--a))}}"
             "@media(prefers-reduced-motion:reduce){.f{animation:none}}</style>")
    body += "</g>" + display.text("pankhllm", 56, 146, 84, "#ffffff", track=-3)
    body += text.text("The LLM gateway that", 60, 380, 38, PALE) + text.text("learns to skip the LLM", 60, 426, 38, PALE)
    svg("wing.svg", 1200, 480, f"pankhllm, the LLM gateway that learns to skip the LLM. A wing made of {QUESTIONS:,} marks, {DECIDED:,} of them bright.", body, style)


def logo():
    """The same wing with five feathers, solid so it holds at 16 pixels."""
    feathers = ""
    for i in range(5):
        t = i / 4
        x, y = 12 + 7 * t, 43 - 25 * t
        ang, length, w = 62 - 66 * t, 19 + 20 * t, 4.6 + 1.6 * t
        feathers += (f'<path fill="{"#ffffff" if i == 4 else TURQUOISE}" transform="translate({x:.1f} {y:.1f}) rotate({ang:.1f})" '
                     f'd="M0 {-w*.55:.1f}C{length*.35:.1f} {-w:.1f} {length*.8:.1f} {-w*.9:.1f} {length:.1f} {w*.5:.1f}C{length*.75:.1f} {w*.75:.1f} {length*.3:.1f} {w*.8:.1f} 0 {w*.45:.1f}Z"/>')
    head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="pankhllm">'
    (OUT.parent / "logo.svg").write_text(f'{head}<rect width="64" height="64" rx="14" fill="{ULTRAMARINE}"/>{feathers}</svg>\n')


def site_wing(decisions):
    """site/wing.json: every mark with the real question behind it. `decisions` is demo/build.sh's output."""
    rows = [json.loads(l) for l in open(decisions)]
    rows.sort(key=lambda r: "op" not in r)              # stable: decided first, like the marks
    assert sum("op" in r for r in rows) == DECIDED and all(r["op"] == r["label"] for r in rows if "op" in r)
    marks, roots = coloured_wing(), []
    out = []
    for m, r in zip(marks, rows):
        root = [round(m[6][0], 1), round(m[6][1], 1), round(m[5], 3)]
        if root not in roots:
            roots.append(root)
        out.append([roots.index(root), *(round(v, 1) for v in m[:4]), r["question"], r.get("op", "")])
    (OUT.parent / "wing.json").write_text(json.dumps({"roots": roots, "marks": out}, separators=(",", ":")))


def race(display, text, name, c):
    w = 800
    own = max(1.0, w * OWN_MS / LLM_MS)
    body = text.text("An LLM decides", 0, 28, 25, c["soft"]) + display.text(f"{LLM_MS:,} ms", w, 30, 32, c["ink"], "end", -0.5)
    body += f'<rect y="46" width="{w}" height="30" fill="{c["llm"]}"/>'
    body += text.text("pankhllm decides", 0, 132, 25, c["soft"]) + display.text(f"{OWN_MS} ms", own + 14, 176, 32, c["ink"], track=-0.5)
    body += f'<rect y="150" width="{own:.2f}" height="30" fill="{c["own"]}"/>'
    svg(f"race-{name}.svg", w, 182, f"Bars drawn to scale: an LLM decides in {LLM_MS:,} ms, pankhllm in {OWN_MS} ms.", body)


def flow(display, text, name, c):
    share, total = DECIDED / QUESTIONS, 84
    a, b = total * share, total * (1 - share)
    top, x0, x1, x2 = 128, 150, 372, 560
    ya, yb = 66, 262                                   # centres of the two outgoing streams
    ribbon = lambda y0, y1, h, col: (
        f'<path fill="{col}" d="M{x1} {y0:.1f}C{x1+95} {y0:.1f} {x2-95} {y1:.1f} {x2} {y1:.1f}V{y1+h:.1f}'
        f'C{x2-95} {y1+h:.1f} {x1+95} {y0+h:.1f} {x1} {y0+h:.1f}Z"/>')
    body = f'<rect x="{x0}" y="{top}" width="{x1-x0+.5}" height="{a:.1f}" fill="{c["own"]}"/>'
    body += f'<rect x="{x0}" y="{top+a:.1f}" width="{x1-x0+.5}" height="{b:.1f}" fill="{c["llm"]}"/>'
    body += ribbon(top, ya - a / 2, a, c["own"]) + ribbon(top + a, yb - b / 2, b, c["llm"])
    body += text.text("Your app", 0, top + total / 2 + 9, 26, c["ink"])
    body += display.text("pankhllm", (x0 + x1) / 2, top - 20, 25, c["ink"], "middle", -0.5)
    body += display.text(f"{share*100:.0f}%", x2 + 18, ya + 2, 34, c["ink"], track=-1) + text.text("answered, no LLM", x2 + 18, ya + 32, 23, c["soft"])
    body += display.text(f"{100-share*100:.0f}%", x2 + 18, yb + 2, 34, c["ink"], track=-1) + text.text("goes to your LLM", x2 + 18, yb + 32, 23, c["soft"])
    y = yb + 74
    mid = (x0 + x1) / 2
    body += (f'<path fill="none" stroke="{c["soft"]}" stroke-width="2.5" stroke-linecap="round" stroke-dasharray="1 8" '
             f'd="M{x2+90} {yb+46}V{y-14}Q{x2+90} {y} {x2+76} {y}H{mid+14}Q{mid} {y} {mid} {y-14}V{top+total+16}"/>'
             f'<path fill="none" stroke="{c["soft"]}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" d="M{mid-8} {top+total+22}L{mid} {top+total+12}L{mid+8} {top+total+22}"/>')
    body += text.text("clean decisions teach it", (mid + x2 + 90) / 2, y + 32, 23, c["soft"], "middle")
    svg(f"flow-{name}.svg", 800, 378, f"Requests from your app reach pankhllm. In the benchmark it answered {share*100:.0f}% with no LLM; the other {100-share*100:.0f}% went to the LLM, and its clean decisions teach pankhllm.", body)


if __name__ == "__main__":
    display, text = Face(sys.argv[1], wght=700), Face(sys.argv[2], wdth=100, wght=450)
    banner(display, text)
    logo()
    if len(sys.argv) > 3:
        site_wing(sys.argv[3])
    for name, colours in THEMES.items():
        race(display, text, name, colours)
        flow(display, text, name, colours)
