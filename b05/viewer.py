"""Build a self-contained, offline results page from the checked scores."""

import argparse
import csv
import html
from pathlib import Path

from .prepare import FIELDS

TITLES = {
    "LastYear": "Repeat last year",
    "Recent3": "Three-year mean",
    "Climatology": "Ten-year mean",
    "DampedHW": "Damped Holt–Winters",
    "NHiTS": "N-HiTS",
}
SUBS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Five-year pollution forecasts · B05</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#f7f8f5,#141b1e);--ink:light-dark(#152d38,#e3edec);--muted:light-dark(#485d65,#adbfca);--line:light-dark(#cedad8,#405156);--mark:light-dark(#00675f,#78d9c4);--fade:color-mix(in srgb,var(--mark) 10%,transparent)}
*{box-sizing:border-box}body{margin:auto;max-width:1010px;padding:clamp(14px,4vw,44px);color:var(--ink);background:var(--bg);font:16px/1.48 system-ui,sans-serif}
header{border-top:4px solid var(--mark);padding-top:16px}small{font-weight:650;color:var(--mark);letter-spacing:.09em}
h1{font:normal clamp(30px,5vw,47px)/1.1 Georgia,serif;letter-spacing:-.03em;margin:14px 0}
p{max-width:77ch;margin:8px 0;color:var(--muted)}nav{display:flex;flex-wrap:wrap;gap:5px;margin:24px 0 12px}
button{font:inherit;font-size:15px;font-weight:550;border:1px solid var(--line);padding:8px 13px;border-radius:6px;background:transparent;color:var(--ink);cursor:pointer}
button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
h2{margin:17px 0 8px;font-size:19px;font-weight:600}
.wrap{overflow-x:auto}table{border-collapse:collapse;min-width:650px;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;border-bottom:1px solid var(--line);text-align:right}
thead th{font-size:13px;font-weight:600;color:var(--muted)}thead tr:first-child th{text-align:center;border-top:1px solid var(--line)}
tbody th,thead tr:first-child th:first-child{text-align:left;font-weight:500;position:sticky;left:0;background:var(--bg)}
td:nth-child(n+6),thead tr:first-child th:last-child,thead tr:last-child th:nth-last-child(-n+2){background:var(--fade)}
strong{color:var(--mark)}td strong{font-weight:750;border-bottom:2px solid currentColor}
footer,section p{font-size:14px}footer{border-top:1px solid var(--line);margin:23px 0}footer p{max-width:96ch}
@media print{nav{display:none}section[hidden]{display:block}section{break-inside:avoid}.wrap{overflow:visible}table{min-width:0;font-size:11px}th,td{padding:6px}}
</style>
<header><small>B05 &nbsp; / &nbsp; EXPLORATORY RESULTS</small>
<h1>Five-year surface pollution forecasts</h1>
<p>A single forecast made at the end of 2020 covers 60 months. The main test is each city's average concentration in 2025. The earlier years show how errors develop.</p></header>
<nav aria-label="Choose pollutant and spatial definition">__BUTTONS__</nav>
<main aria-live="polite">__SECTIONS__</main>
<footer><h2>Reading the results</h2>
<p><strong>MAE</strong> measures the average size of a city's miss. <strong>RMSE</strong> gives extra weight to large misses. Each city counts equally. The four shared models show the average of three separately scored fits. Compare numbers within a pollutant.</p>
<p>The main view weights each city's grid cells by the number of project locations in them. The alternate PM₂.₅ view assigns just the most frequent cell. Both are provisional estimates from the CAMS grid. Neither is a station measurement.</p>
<p>These scores cover reference methods only. Team model forecasts have not been supplied.</p>
</footer>
<script>
const buttons=Array.from(document.querySelectorAll("nav button"));
const sections=Array.from(document.querySelectorAll("main section"));
buttons.forEach((btn,i)=>btn.addEventListener("click",()=>{
 buttons.forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
 sections.forEach((s,j)=>s.hidden=i!==j);
}));
</script></html>"""


def render(path):
    buttons, sections = [], []
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    fields = [f"{year}_{m}" for year in (2021, 2023, 2025) for m in ("mae", "rmse")]
    for mode, pol in [("weighted", p) for p in FIELDS] + [("dominant", "PM2.5")]:
        data = [r for r in rows if r["pollutant"] == pol and r["spatial"] == mode]
        if not data:
            continue
        data.sort(key=lambda r: float(r["2025_mae"]))
        label = pol.translate(SUBS) + (" · single cell" if mode == "dominant" else "")
        active = not sections
        key = f"s{len(sections)}"
        buttons.append(
            f'<button aria-controls="{key}" aria-pressed="{str(active).lower()}">{label}</button>'
        )
        body = []
        for row in data:
            cells = []
            for name in fields:
                val = float(row[name])
                text = f"{val:.3f}"
                if val == min(float(r[name]) for r in data):
                    text = f"<strong>{text}</strong>"
                cells.append(f"<td>{text}</td>")
            method = html.escape(TITLES.get(row["method"], row["method"]))
            body.append(f'<tr><th scope="row">{method}</th>{"".join(cells)}</tr>')
        n = int(data[0]["cities"])
        sections.append(f"""
        <section id="{key}" {"" if active else "hidden"}>
        <h2>{label} &nbsp;·&nbsp; {n} cities &nbsp;·&nbsp; µg/m³</h2>
        <div class="wrap"><table aria-label="Annual errors for {label}">
        <thead><tr><th rowspan="2" scope="col">Method</th><th colspan="2">2021</th><th colspan="2">2023</th><th colspan="2">2025 · primary</th></tr>
        <tr>{'<th scope="col">MAE</th><th scope="col">RMSE</th>' * 3}</tr></thead>
        <tbody>{"".join(body)}</tbody></table></div>
        <p>Lower is better. Each column's lowest error is underlined. Rows are sorted by 2025 MAE.</p>
        </section>""")
    if not sections:
        raise ValueError("No matching results")
    return PAGE.replace("__BUTTONS__", "".join(buttons)).replace(
        "__SECTIONS__", "".join(sections)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    a = parser.parse_args()
    (a.results / "overview.html").write_text(
        render(a.results / "table_b05.csv"), encoding="utf-8"
    )
