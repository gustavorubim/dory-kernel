"""Prepare two standalone inference charts for local viewing or GitHub Pages."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "build/inference-pages"
TITLES = {"mac": "Mac · M4 MacBook Air · Metal", "windows": "Windows · RTX 4070 · CUDA"}


def render(platform):
    """Update only presentation text and navigation, leaving the ledger payload intact."""
    source = ROOT / platform / "experiments/chart.html"
    html = source.read_text(encoding="utf-8")
    header, payload = html.split('<script id="data" type="application/json">', 1)
    data, script = payload.split("</script>", 1)
    links = " &nbsp; · &nbsp; ".join(
        f'<a style="color:inherit" href="{name}.html">{title}</a>'
        for name, title in TITLES.items()
    )
    header = header.replace("<body>", f'<body><nav aria-label="Inference charts">{links}</nav>')
    header = header.replace("Dory2.0 hill climb", f"Dory 2.0 inference · {TITLES[platform]}")
    for original, replacement in (
        ("Best score ", "Latest accepted score "),
        ("Peak memory", "Measured memory"),
        ("r.quality.kl.toFixed(4)", "r.quality.kl.toExponential(2)"),
    ):
        if original not in script:
            raise ValueError(f"Chart format changed. Review the label {original!r}.")
        script = script.replace(original, replacement)
    return header + '<script id="data" type="application/json">' + data + "</script>" + script


if __name__ == "__main__":
    PAGES.mkdir(parents=True, exist_ok=True)
    for platform in TITLES:
        (PAGES / f"{platform}.html").write_text(render(platform), encoding="utf-8")
    (PAGES / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Dory inference charts</title>'
        '<meta http-equiv="refresh" content="0; url=mac.html">'
        '<a href="mac.html">Mac</a> · <a href="windows.html">Windows</a></html>',
        encoding="utf-8",
    )
    print(PAGES / "index.html")
