"""Prepare all three inference charts for local viewing or GitHub Pages."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "build/inference-pages"
TITLES = {
    "mac": "Mac Inference · Metal · M4 MacBook Air",
    "windows": "Windows Inference · CUDA · RTX 4070",
    "assembly": "Windows Inference · Assembly · RTX 4070",
}
LINKS = " &nbsp; · &nbsp; ".join(
    f'<a style="color:inherit" href="{name}.html">{title}</a>'
    for name, title in TITLES.items()
)
NAV = f'<nav aria-label="Inference charts">{LINKS}</nav>'


def render(platform, *, navigation=True):
    """Update only presentation text and navigation, leaving the ledger payload intact."""
    if platform == "assembly":
        html = (ROOT / "docs/figures/hill-climb-assembly.html").read_text(encoding="utf-8")
        if html.count("</style>") != 1:
            raise ValueError("Unexpected assembly chart header")
        return html.replace("</style>", "</style>" + NAV, 1) if navigation else html

    source = ROOT / platform / "experiments/chart.html"
    html = source.read_text(encoding="utf-8")
    header, payload = html.split('<script id="data" type="application/json">', 1)
    data, script = payload.split("</script>", 1)
    if navigation:
        header = header.replace("<body>", "<body>" + NAV)
    title = f"Dory 2.0 · {TITLES[platform]}"
    header = header.replace("Dory2.0 hill climb", title)
    header = header.replace("Best so far (main)", "Accepted engine")
    header = header.replace("Merged branch", "Accepted attempt").replace("Rejected branch", "Rejected attempt")
    if f"<title>{title}</title>" not in header or f"<h1>{title}</h1>" not in header:
        raise ValueError(f"Unexpected title in {source}")
    for original, replacement in (
        ("Best score ", "Latest accepted score "),
        ("${fmt.score(top_.score)}: ${fmt.decode(top_.metrics.decode)} in",
         "${fmt.score(top_.score)} (${label(top_)}). Decode ${fmt.decode(top_.metrics.decode)} "
         "(${(top_.metrics.decode / base.metrics.decode).toFixed(2)}× llama.cpp) in"),
        ("decode:v=>v.toFixed(1)", "decode:v=>v.toFixed(2)"),
        ("Peak memory", "Measured memory"),
        ("r.quality.kl.toFixed(4)", "r.quality.kl.toExponential(2)"),
    ):
        if original in script:
            script = script.replace(original, replacement)
        elif replacement not in script:
            raise ValueError(f"Chart format changed. Review the label {original!r}.")
    return header + '<script id="data" type="application/json">' + data + "</script>" + script


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-charts", action="store_true",
                        help="Also apply publication labels to the two tracked HTML charts")
    args = parser.parse_args()
    PAGES.mkdir(parents=True, exist_ok=True)
    for platform in TITLES:
        page = render(platform)
        if args.refresh_charts and platform != "assembly":
            chart = ROOT / platform / "experiments/chart.html"
            chart.write_text(render(platform, navigation=False), encoding="utf-8")
        (PAGES / f"{platform}.html").write_text(page, encoding="utf-8")
    (PAGES / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Dory inference charts</title>'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<body><h1>Dory inference charts</h1>{NAV}</body></html>',
        encoding="utf-8",
    )
    print(PAGES / "index.html")
