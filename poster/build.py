"""Build the showcase poster: fill charts and QR codes into poster.html and print it to PDF.

    .venv\\Scripts\\python.exe poster\\build.py            # every layout
    .venv\\Scripts\\python.exe poster\\build.py portrait   # one layout

Numbers come from figures/data/f0_hero.csv (paper summary figure) and poster/data/live_comparison.csv.
Writes poster/out/poster-<layout>.html, .pdf and a PNG preview per layout.
To add the real print size once it is known, add an entry to LAYOUTS.
"""
import csv
import html
import math
import re
import subprocess
import sys
from pathlib import Path

import segno

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# Runs in the built page: lists every block whose content spills out of it or past the page margin.
CHECK = """<script>
addEventListener("load", () => {
  const poster = document.querySelector(".poster"), r = [], mm = (px) => (px * 25.4 / 96).toFixed(0) + " mm";
  const limit = poster.getBoundingClientRect().bottom - parseFloat(getComputedStyle(poster).paddingBottom);
  const right = poster.getBoundingClientRect().right - parseFloat(getComputedStyle(poster).paddingRight);
  for (const el of poster.children) {
    const name = el.className, b = el.getBoundingClientRect();
    if (el.scrollHeight > el.clientHeight + 2) r.push(`${name}: content ${mm(el.scrollHeight - el.clientHeight)} too tall`);
    if (el.scrollWidth > el.clientWidth + 2) r.push(`${name}: content ${mm(el.scrollWidth - el.clientWidth)} too wide`);
    if (b.bottom > limit + 1) r.push(`${name}: ${mm(b.bottom - limit)} past the bottom margin`);
    if (b.right > right + 1) r.push(`${name}: ${mm(b.right - right)} past the right margin`);
  }
  document.body.dataset.overflow = r.join(" | ") || "none";
});
</script>"""

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"

# Physical size in mm and the grid for each layout. 1rem = 10 pt * s, with s scaling by page area (A0 = 1).
LAYOUTS = {
    "portrait": dict(  # A0 portrait, 841 x 1189 mm
        w=841, h=1189, margin="11rem", gap="4rem", cols="1fr 1fr",
        rows="auto auto auto 1fr auto",
        areas='"head head" "hero hero" "why sets" "live how" "try try"',
        h1="9.6rem", h1_measure="200rem", hero_cols="0.78fr 1.22fr", try_cols="1fr auto", qr="22rem", ex="3.8rem"),
    "landscape": dict(  # 6 x 3 ft backdrop, 1829 x 914 mm
        w=1829, h=914, margin="10rem", gap="4rem", cols="1.1fr 1fr 1fr 1fr",
        rows="auto auto 1fr",
        areas='"head head head head" "hero why sets live" "hero why how try"',
        h1="10.5rem", h1_measure="300rem", hero_cols="1fr", try_cols="1fr", qr="21rem", ex="3.5rem"),
}


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def esc(s):
    return html.escape(s, quote=True)


def bars(rows, vmax, ticks_note, room="12rem"):
    """Horizontal bars. rows: (name_html, value, css_class, suffix_html); room: space kept for the value label."""
    out = [f'<div class="bars" style="--room:{room}">']
    for name, v, cls, suffix in rows:
        pct = 100 * v / vmax
        out.append(f'<div class="name">{name}</div><div class="track">'
                   f'<div class="bar {cls}" style="width:{pct:.2f}%"></div>'
                   f'<div class="val" style="left:{pct:.2f}%">{v:.1f}%{suffix}</div></div>')
    out.append('</div>')
    out.append(f'<p class="axis-note">{ticks_note}</p>')
    return "\n".join(out)


def chart_hero():
    a = [r for r in read_csv(ROOT / "figures/data/f0_hero.csv") if r["panel"] == "a"]
    v = {r["item"]: float(r["wer"]) for r in a}
    rows = [
        ("<b>Whisper-medium, as is</b><span>Bangla checkpoint, zero-shot</span>", v["zero-shot greedy"], "base", ""),
        ("<b>+ pick among 12 guesses</b><span>MBR rescoring</span>", v["MBR rescoring"], "base", ""),
        ("<b>Perfect pick from the list</b><span>12 guesses + best guess; needs the answer</span>", v["best in list (ceiling)"], "ceiling", ""),
        ("<b>+ learned spelling variants</b><span>no retraining</span>", v["list correction (no retraining)"], "fix", ""),
        ("<b>Our fine-tuned model</b><span>~300 h of public Bangla speech</span>", v["final model (fine-tuned)"], "ours", ""),
    ]
    return bars(rows, max(v for _, v, _, _ in rows), "Word error rate (%) on the held-out media test set. Bars start at 0.")


def chart_sets():
    b = {r["item"]: r for r in read_csv(ROOT / "figures/data/f0_hero.csv") if r["panel"] == "b"}
    sets = [("DL Sprint eval", "media: drama, news"), ("FLEURS", "read speech"),
            ("Kathbath valid", "read, many speakers"), ("Common Voice", "read, crowd-sourced")]
    lo_ax, hi_ax = 5, 27

    def x(val):
        return 100 * (float(val) - lo_ax) / (hi_ax - lo_ax)

    out = ['<div class="legend"><span><i style="background:var(--base)"></i>Whisper-medium, as is</span>'
           '<span><i style="background:var(--ours)"></i>Our fine-tuned model</span></div>', '<div class="dumb">']
    for name, sub in sets:
        z, f = b[f"{name}: zero-shot"], b[f"{name}: final"]
        xz, xf = x(z["wer"]), x(f["wer"])
        shown = name.replace(" valid", "")
        out.append(f'<div class="name">{esc(shown)}<span>{esc(sub)}</span></div><div class="track">'
                   f'<div class="link" style="left:{xf:.2f}%;width:{xz - xf:.2f}%"></div>'
                   f'<div class="ci" style="left:{x(z["lo"]):.2f}%;width:{x(z["hi"]) - x(z["lo"]):.2f}%;background:var(--base)"></div>'
                   f'<div class="ci" style="left:{x(f["lo"]):.2f}%;width:{x(f["hi"]) - x(f["lo"]):.2f}%;background:var(--ours)"></div>'
                   f'<div class="dot" style="left:{xz:.2f}%;background:var(--base)"></div>'
                   f'<div class="dot" style="left:{xf:.2f}%;background:var(--ours)"></div>'
                   f'<div class="v" style="left:calc({x(z["hi"]):.2f}% + 2.4rem);color:var(--ink-2)">{float(z["wer"]):.1f}</div>'
                   f'<div class="v" style="right:calc({100 - x(f["lo"]):.2f}% + 2.4rem)">{float(f["wer"]):.1f}</div>'
                   '</div>')
    ticks = "".join(f'<span style="left:{x(t):.2f}%">{t}%</span>' for t in range(lo_ax, hi_ax + 1, 5))
    out.append(f'<div class="ticks">{ticks}</div></div>')
    return "\n".join(out)


def chart_live():
    rows = []
    for r in read_csv(HERE / "data/live_comparison.csv"):
        cls = "ours" if r["kind"] == "ours" else "other"
        name = f'<b>{esc(r["system"])}</b><span>{esc(r["hardware"])}</span>'
        keeps = "" if r["keeps_up"] == "yes" else "<small>falls behind</small>"
        suffix = f'<small>{float(r["median_delay_s"]):.1f} s delay</small>{keeps}'
        rows.append((name, float(r["wer"]), cls, suffix))
    ours = next(v for _, v, c, _ in rows if c == "ours")
    others = [v for _, v, c, _ in rows if c == "other"]
    fewer = sorted(round(100 * (1 - ours / o)) for o in others)
    note = (f"Word error rate while captioning in real time. Ours makes {fewer[0]}–{fewer[-1]}% fewer errors; "
            "the others show words sooner.")
    return bars(rows, max(v for _, v, _, _ in rows), note, room="13rem")


def chart_example():
    rows = {r["row"]: [r[f"w{i}"] for i in range(1, 8)] for r in read_csv(ROOT / "figures/data/f1_example.csv")}
    ref = rows["reference"]
    guesses = [k for k in rows if k.startswith("candidate")]
    col = next(i for i in range(7) if all(rows[g][i] != ref[i] for g in guesses))  # word every guess gets wrong
    shared = rows[guesses[0]][col]

    def row(label, words, good=False, cls=""):
        cells = []
        for i, w in enumerate(words):
            c = "w"
            if w != ref[i]:
                c += " err"
            elif good and i == col:
                c += " good"
            cells.append(f'<span class="{c}">{esc(w)}</span>')
        return f'<span class="rl {cls}">{esc(label)}</span>' + "".join(cells)

    out = ['<div class="example">', '<span class="rl">Correct</span>' +
           "".join(f'<span class="w" style="font-weight:700">{esc(w)}</span>' for w in ref),
           '<span class="sep"></span>']
    for i, g in enumerate(guesses[:3]):
        out.append(row(f"Guess {i + 1}", rows[g]))
    out.append(f'<span class="rl"></span><span class="muted">… guesses 4–{len(guesses)}: '
               f'all {len(guesses)} write <span class="bn">{esc(shared)}</span></span>')
    out.append('<span class="sep"></span>')
    out.append(row("Our model", rows["final model"], good=True))
    out.append('</div>')
    return "\n".join(out)


def qr(match):
    url, title, shown = match.group(1).split("|")
    svg = segno.make(url, error="m").svg_inline(dark="#1c1b19", light="#ffffff", border=4, omitsize=True)
    return f'<div class="qr">{svg}<b>{esc(title)}</b><span>{esc(shown)}</span></div>'


def size_css(L):
    s = math.sqrt(L["w"] * L["h"] / (841 * 1189))
    return (f'@page {{ size: {L["w"]}mm {L["h"]}mm; margin: 0; }}\n'
            f':root {{ --s: {s:.4f}; --w: {L["w"]}mm; --h: {L["h"]}mm; --margin: {L["margin"]}; --gap: {L["gap"]};'
            f' --cols: {L["cols"]}; --rows: {L["rows"]}; --areas: {L["areas"]}; --h1: {L["h1"]};'
            f' --h1-measure: {L["h1_measure"]}; --hero-cols: {L["hero_cols"]}; --try-cols: {L["try_cols"]};'
            f' --qr: {L["qr"]}; --ex: {L["ex"]}; }}')


def build(name):
    L = LAYOUTS[name]
    page = (HERE / "poster.html").read_text(encoding="utf-8")
    charts = {"hero": chart_hero(), "sets": chart_sets(), "live": chart_live(), "example": chart_example()}
    page = re.sub(r"<!--CHART:(\w+)-->", lambda m: charts[m.group(1)], page)
    page = re.sub(r"<!--QR:([^>]+?)-->", qr, page)
    page = page.replace("/*SIZE*/", size_css(L))
    page = page.replace("</body>", CHECK + "\n</body>")
    OUT.mkdir(exist_ok=True)
    out = OUT / f"poster-{name}.html"
    out.write_text(page, encoding="utf-8")
    dom = subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--virtual-time-budget=5000", "--dump-dom",
                          out.as_uri()], capture_output=True, text=True, encoding="utf-8").stdout
    m = re.search(r'data-overflow="([^"]*)"', dom)
    print(f"[{name}] overflow: {html.unescape(m.group(1)) if m else 'check did not run'}")
    subprocess.run([sys.executable, str(HERE / "tools/render.py"), str(out), "--dpi", "25"], check=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or LAYOUTS:
        build(n)
