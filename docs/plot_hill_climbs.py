#!/usr/bin/env python3
"""Render read-only, static SVG summaries of the real research ledgers.

No dependencies beyond Python 3. Run from the repository with --ref to pin a
historical Git snapshot, or pass both ledger paths and --snapshot for exports.
This script does not run the judge or modify a ledger, engine, or config.
"""
import argparse
import html
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BG, CARD, TEXT, MUTED, GRID = "#f2f6fb", "#ffffff", "#182a40", "#53677c", "#e3e9f1"
ACCEPT, REJECT, BASE, BATTERY = "#087f8c", "#75879b", "#61748d", "#d77d0a"
PANEL_KEYS = [
    ("score", "Composite score", "Higher is better", "score"),
    ("decode", "Decode", "Higher is better", "tok/s"),
    ("prefill", "Prefill", "Higher is better", "tok/s"),
    ("memory", "Peak memory", "Lower is better", "GB"),
]


def parse(source):
    rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    if not rows or any(row.get("demo") for row in rows):
        raise ValueError("A real, nonempty ledger is required")
    base_rows = [row for row in rows if row["kind"] == "baseline"]
    if not base_rows:
        raise ValueError("No baseline in ledger")
    attempts = [row for row in rows if row["kind"] == "experiment"]
    merged = [row for row in attempts if row["verdict"] == "merge"]
    if not merged:
        raise ValueError("No accepted experiment in ledger")
    return base_rows[-1], attempts, merged[-1], len(base_rows)


def value(row, key):
    result = row.get("score") if key == "score" else (row.get("metrics") or {}).get(key)
    return result if isinstance(result, (int, float)) and math.isfinite(result) else None


def nice_step(max_value):
    power = 10 ** math.floor(math.log10(max_value / 4))
    return next(factor * power for factor in (1, 2, 2.5, 5, 10) if factor * power >= max_value / 4)


def fmt(x, decimals=2):
    return f"{x:.{decimals}f}".rstrip("0").rstrip(".")


def label(row):
    return f"#{row['id']} {row['slug']}" + (f" (try {row['attempt']})" if row.get("attempt", 1) > 1 else "")


def render(title, snapshot, base, attempts, final, revisions):
    # Draw a fixed, high-contrast canvas for GitHub light/dark themes.
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="880" viewBox="0 0 1280 880" role="img" aria-labelledby="chart-title chart-desc">']
    def add(tag, attrs, body=None):
        data = " ".join(f'{k.replace("_", "-")}="{html.escape(str(v), quote=True)}"' for k, v in attrs.items())
        out.append(f"<{tag} {data}/>" if body is None else f"<{tag} {data}>{html.escape(str(body))}</{tag}>")
    def text(x, y, content, size=15, fill=TEXT, weight=400, align="start"):
        add("text", dict(x=x, y=y, font_family="Inter, Segoe UI, Helvetica, Arial, sans-serif", font_size=size, fill=fill, font_weight=weight, text_anchor=align), content)
    def rect(x, y, w, h, fill, rx=0):
        add("rect", dict(x=x, y=y, width=w, height=h, fill=fill, rx=rx))
    def line(x1, y1, x2, y2, color, width=1, dash=None):
        attrs = dict(x1=round(x1, 3), y1=round(y1, 3), x2=round(x2, 3), y2=round(y2, 3), stroke=color, stroke_width=width)
        if dash:
            attrs["stroke_dasharray"] = dash
        add("line", attrs)
    def circle(x, y, r, fill, stroke=None, width=1):
        attrs = dict(cx=round(x, 3), cy=round(y, 3), r=r, fill=fill)
        if stroke:
            attrs.update(stroke=stroke, stroke_width=width)
        add("circle", attrs)
    count = len(attempts)
    wins = sum(row["verdict"] == "merge" for row in attempts)
    add("title", {"id":"chart-title"}, f"Dory 2.0 — {title} research hill climb")
    add("desc", {"id":"chart-desc"}, "Four panels show the cumulative accepted path and rejected attempts, each normalized to its own machine's latest llama.cpp baseline. Peak memory is better when lower.")
    rect(0, 0, 1280, 880, BG)
    text(39, 57, f"Dory 2.0 | {title}", 32, TEXT, 750)
    text(40, 89, f"Real ledger  •  {count} attempts / {wins} accepted  •  snapshot {snapshot[:12]}  •  K=2", 17, MUTED, 500)

    line(42, 119, 76, 119, ACCEPT, 3)
    circle(58, 119, 5, ACCEPT, CARD, 1)
    text(84, 125, "Accepted path", 15, TEXT, 500)
    line(238, 114, 248, 124, REJECT, 2.3)
    line(238, 124, 248, 114, REJECT, 2.3)
    text(258, 125, "Rejected / invalid", 15, TEXT, 500)
    line(433, 119, 469, 119, BASE, 2, "7 5")
    text(477, 125, "llama.cpp baseline (1×)", 15, TEXT, 500)
    if any(row.get("power") == "battery" for row in attempts):
        circle(689, 119, 7, "none", BATTERY, 2)
        text(703, 125, "Battery run", 15, TEXT, 500)

    def panel(x, y, key, name, direction, unit):
        width, height = 590, 323
        rect(x, y, width, height, CARD, 14)
        b, a = value(base, key), value(final, key)
        if b is None or b <= 0 or a is None:
            raise ValueError(f"Missing baseline or final value for {key}")
        ratio = a / b
        text(x+24, y+38, name, 23, TEXT, 650)
        text(x+24, y+64, direction, 14, MUTED, 400)
        text(x+width-24, y+36, f"{ratio:.2f}×", 25, ACCEPT, 750, "end")
        raw = f"{a:.2f} {unit}" if key != "score" else "Recorded ledger score"
        text(x+width-24, y+62, raw, 14, MUTED, 500, "end")
        vals = [(value(row, key) / b if value(row, key) is not None else None) for row in attempts]
        top = max([1.0] + [v for v in vals if v is not None]) * 1.10
        step = nice_step(top)
        ceiling = math.ceil(top / step) * step
        left, right, plot_top, bottom = x+56, x+width-29, y+88, y+height-50
        def X(i): return left + (right-left)*i/max(1,count)
        def Y(v): return bottom - (bottom-plot_top)*v/ceiling
        for n in range(round(ceiling / step)+1):
            tick = n * step
            yy = Y(tick)
            line(left, yy, right, yy, GRID)
            text(left-8, yy+4.7, f"{fmt(tick)}×", 13, MUTED, 500, "end")
        line(left, Y(1), right, Y(1), BASE, 1.5, "7 5")
        xs = sorted(set([0, count] + list(range(5 if count > 12 else 3, count, 5 if count > 12 else 3))))
        for t in xs:
            xx = X(t)
            line(xx, bottom, xx, bottom+4, GRID)
            text(xx, bottom+20, str(t), 13, MUTED, 500, "middle")
        text((left+right)/2, y+height-7, "Attempt in ledger order (0 = baseline)", 12, MUTED, 500, "middle")

        accepted = 1
        points = [f"M {X(0):.3f} {Y(accepted):.3f}"]
        for i, (row, v) in enumerate(zip(attempts, vals), 1):
            xx = X(i)
            points.append(f"H {xx:.3f}")
            if row["verdict"] == "merge" and v is not None:
                points.append(f"V {Y(v):.3f}")
                accepted = v
        add("path", dict(d=" ".join(points), stroke=ACCEPT, stroke_width=3, fill="none", stroke_linejoin="round"))
        circle(X(0), Y(1), 4.5, CARD, BASE, 1.8)
        for i, (row, v) in enumerate(zip(attempts, vals), 1):
            xx, yy = X(i), Y(v) if v is not None else bottom
            out.append("<g>")
            desc = f"{label(row)} | {row['verdict']} | {v:.3f}× baseline" if v is not None else f"{label(row)} | {row['verdict']} | no measurement"
            add("title", {}, desc)
            if row["verdict"] == "merge" and v is not None:
                circle(xx, yy, 4.8, ACCEPT, CARD, 1.5)
            else:
                line(xx-4.4, yy-4.4, xx+4.4, yy+4.4, REJECT, 2)
                line(xx-4.4, yy+4.4, xx+4.4, yy-4.4, REJECT, 2)
            if row.get("power") == "battery":
                circle(xx, yy, 8, "none", BATTERY, 1.6)
            out.append("</g>")

    for idx, (key, name, direction, unit) in enumerate(PANEL_KEYS):
        panel(40 + 610*(idx%2), 151 + 337*(idx//2), key, name, direction, unit)
    footer = "All ratios use the last recorded baseline on that machine; rejected measurements do not replace the accepted path."
    if revisions > 1:
        footer = "Corrected baseline used (second recorded row); the earlier memory reading included reclaimable file pages."
    text(40, 838, footer, 13, MUTED, 500)
    text(40, 862, "Four frozen speed prompts; greedy decode, 96 generated tokens per prompt. Not a general-purpose quality benchmark.", 13, MUTED)
    out.append("</svg>")
    return "\n".join(out) + "\n"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Git ref to read both ledgers from")
    parser.add_argument("--mac-ledger", type=Path)
    parser.add_argument("--windows-ledger", type=Path)
    parser.add_argument("--snapshot", help="Source commit for explicit exported ledgers")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    if args.mac_ledger or args.windows_ledger or args.snapshot:
        if not (args.mac_ledger and args.windows_ledger and args.snapshot):
            parser.error("Provide both ledger paths and --snapshot together")
        snapshot = args.snapshot
        data = [args.mac_ledger.read_text(encoding="utf-8"), args.windows_ledger.read_text(encoding="utf-8")]
    else:
        snapshot = git("rev-parse", args.ref)
        data = [git("show", f"{snapshot}:{machine}/experiments/ledger.jsonl") for machine in ("mac", "windows")]
    args.out.mkdir(parents=True, exist_ok=True)
    for machine, title, source in zip(("mac", "windows"), ("M4 MacBook Air / Metal", "RTX 4070 / CUDA"), data):
        base, attempts, final, revisions = parse(source)
        output = args.out / f"hill-climb-{machine}.svg"
        output.write_text(render(title, snapshot, base, attempts, final, revisions), encoding="utf-8")
        print(f"{machine}: {len(attempts)} attempts; latest accepted {label(final)}; score {final['score']:.3f}; {output.name}")


if __name__ == "__main__":
    main()
