# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: GNU LGPL v3
"""Build the static web page docs/index.html (GitHub Pages) from docs/template.html and docs/data.json.

The data are aggregates only (mean predicted valence/arousal per parliament and year, computed from
submissions/submission_combined.csv); they are inlined so that the page also works when opened as a local file.
Usage: python docs/build_site.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def build() -> Path:
    """Inline the aggregated data into the template and write index.html."""
    data = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    html = (HERE / "template.html").read_text(encoding="utf-8")
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    html = html.replace("__N_SPEECHES__", f"{data['n_speeches']:,}")
    out = HERE / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    print("written", build())
