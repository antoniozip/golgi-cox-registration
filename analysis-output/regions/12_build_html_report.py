"""Render the results report to one self-contained HTML file (figures embedded as base64).
Run:  uvx --with markdown python analysis-output/regions/12_build_html_report.py [REPORT.md]
(default: the 2026-11-04 round-1 report)."""
import base64, re, sys
from pathlib import Path
import markdown

HERE = Path(__file__).parent
SRC = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "2026-11-04--neurite-orientation--r01--region-layer-hemisphere-analysis.md"
OUT = SRC.with_suffix(".html")
CSS = """
:root{--bg:#fff;--fg:#1c2128;--muted:#59636e;--line:#d0d7de;--accent:#0b5cad;--code:#f3f5f7;--th:#eef1f4}
@media (prefers-color-scheme:dark){:root{--bg:#14181d;--fg:#e4e8ec;--muted:#98a2ad;--line:#343c45;--accent:#6cb0f5;--code:#1d232a;--th:#222a33}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 16px 80px}
h1{font-size:1.7rem;line-height:1.25;margin:.2em 0 .3em}h2{font-size:1.3rem;margin:2.2em 0 .6em;padding-top:.6em;border-top:1px solid var(--line)}
h3{font-size:1.08rem;margin:1.6em 0 .5em}p,li{max-width:75ch}li{margin:.25em 0}
code{background:var(--code);padding:.1em .35em;border-radius:4px;font-size:.88em}
table{border-collapse:collapse;display:block;overflow-x:auto;margin:1em 0;font-size:.92rem}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}th{background:var(--th)}
img{max-width:100%;height:auto;display:block;margin:1em 0;border:1px solid var(--line);border-radius:6px;background:#fff}
.meta{color:var(--muted);font-size:.88rem;border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:0 0 1.2em}
a{color:var(--accent)}
"""
text = SRC.read_text()
m = re.match(r"---\n(.*?)\n---\n", text, re.S)
front = dict(l.split(": ", 1) for l in m.group(1).splitlines() if re.match(r"^\w+: ", l)) if m else {}
body = text[m.end():] if m else text
mt = re.search(r"^# (.+)$", body, re.M)
title = mt.group(1) if mt else SRC.stem
html = markdown.markdown(body, extensions=["tables", "fenced_code"])
def embed(mo):
    data = base64.b64encode((HERE / mo.group(1)).read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'
html = re.sub(r'src="(figures/[^"]+)"', embed, html)
meta = f'<div class="meta">{front.get("type", "")} · {front.get("date", "")} · line: {front.get("experiment_line", "")} · round {front.get("round", "")} · status: {front.get("status", "")}</div>'
OUT.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
               f"<title>{title}</title><style>{CSS}</style></head><body><main>{meta}{html}</main></body></html>")
print(OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")
