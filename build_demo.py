"""Build the D3 interface from viz/template.html + viz/data.js (written by analyze.py).

    python build_demo.py [path/to/d3.min.js]

Writes, all in viz/:
  index.html             the interface (open it in a browser, or serve viz/ with GitHub Pages)
  d3.v7.min.js           D3 v7.9.0 (copied from the given path, else downloaded from cdnjs)
  data_lr.js, data_gb.js per-model data, split so that no file exceeds ~3 MB
Everything is local, so index.html also works offline.
"""
import json
import pathlib
import sys
import urllib.request

V = pathlib.Path("viz")
CDN_URL = "https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"
CDN_TAG = f'<script src="{CDN_URL}"></script>'

# D3 library, stored next to the page
if len(sys.argv) > 1:
    lib = pathlib.Path(sys.argv[1]).read_text()
elif (V / "d3.v7.min.js").exists():
    lib = (V / "d3.v7.min.js").read_text()
else:
    lib = urllib.request.urlopen(CDN_URL, timeout=60).read().decode()
(V / "d3.v7.min.js").write_text(lib)

# split window.DATA = {...} into one file per model
raw = (V / "data.js").read_text().strip()
data = json.loads(raw[raw.index("{"):].rstrip(";"))
for m, payload in data["models"].items():
    js = ("window.DATA = window.DATA || {features: %s, models: {}};\n"
          "window.DATA.models.%s = %s;\n") % (json.dumps(data["features"]), m,
                                               json.dumps(payload, separators=(",", ":")))
    (V / f"data_{m}.js").write_text(js)

t = (V / "template.html").read_text()
tags = "".join(f'<script src="data_{m}.js"></script>' for m in data["models"])
body = (t.replace(CDN_TAG, '<script src="d3.v7.min.js"></script>')
         .replace("<script>/*DATA*/</script>", tags))
head = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">')
(V / "index.html").write_text(head + body + "</html>")
print("wrote viz/index.html, viz/d3.v7.min.js,", ", ".join(f"viz/data_{m}.js" for m in data["models"]))
