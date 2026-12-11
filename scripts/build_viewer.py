"""Builds the browser viewer from viewer_data.json (run export_viewer.py first):
viewer/data.js                   the exported gains and tables as a script (so the page also opens from disk)
viewer/drift_viewer_offline.html one self-contained file with everything inlined, for use without a network."""
import json, pathlib, re

v = pathlib.Path("viewer")
data = "window.VIEWER_DATA = " + json.dumps(json.load(open("viewer_data.json")), separators=(",", ":")) + ";\n"
(v / "data.js").write_text(data)
html = (v / "index.html").read_text()
html = html.replace('<link rel="stylesheet" href="style.css">', "<style>\n" + (v / "style.css").read_text() + "</style>")
for name in ("three.min.js", "data.js", "sim.js", "app.js"):
    src = (v / name).read_text().replace("</script", "<\\/script")
    tag = f'<script src="{name}"></script>'
    assert tag in html, name
    html = html.replace(tag, "<script>\n" + src + "\n</script>")
assert 'src="three.min.js"' not in html
(v / "drift_viewer_offline.html").write_text(html)
print("viewer/data.js and viewer/drift_viewer_offline.html written:", len(html) // 1024, "kB")
