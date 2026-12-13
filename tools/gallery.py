"""Write videos/index.html, an offline gallery of the recordings listed in videos/index.csv.

  python tools/gallery.py [videos_dir]
  python tools/gallery.py --self-test
"""
import csv
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1] / "videos"

PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Demonstration videos</title>
<style>
body { font-family: sans-serif; margin: 1em; }
table { border-collapse: collapse; margin-bottom: 1em; }
th, td { border: 1px solid #ccc; padding: 4px 10px; text-align: right; }
main { display: grid; grid-template-columns: repeat(auto-fill, minmax(256px, 1fr)); gap: 12px; }
figure { margin: 0; }
[hidden] { display: none; }
video { width: 100%; aspect-ratio: 256 / 290; background: #000; }
</style>
<h1>Demonstration videos</h1>
@SUMMARY@
<p>
<label>Task <select id="task"><option value="">all</option>@TASKS@</select></label>
<label>Outcome <select id="outcome"><option value="">all</option><option>success</option><option>failure</option></select></label>
<span id="shown" aria-live="polite"></span>
</p>
<main>
@CARDS@
</main>
<script>
const cards = [...document.querySelectorAll("figure")];
// only players near the viewport hold a file: browsers cap how many can be loaded at once
const lazy = new IntersectionObserver(entries => {
  for (const {target: v, isIntersecting} of entries) {
    if (isIntersecting && !v.getAttribute("src")) {
      v.preload = "metadata";
      v.src = v.dataset.src;
    } else if (!isIntersecting && v.getAttribute("src") && v.paused && !document.fullscreenElement) {
      v.removeAttribute("src");
      v.load();
    }
  }
}, {rootMargin: "600px"});
document.querySelectorAll("video").forEach(v => lazy.observe(v));
const task = document.getElementById("task"), outcome = document.getElementById("outcome");
function filter() {
  let n = 0;
  for (const c of cards) {
    c.hidden = (task.value && c.dataset.task !== task.value) || (outcome.value && c.dataset.outcome !== outcome.value);
    if (c.hidden) c.querySelector("video")?.pause();
    else n++;
  }
  document.getElementById("shown").textContent = n + " of " + cards.length + " shown";
}
task.onchange = outcome.onchange = filter;
filter();
</script>
"""


def read_latest(index):
    """{(task, seed): row}, later rows winning, and the number of unreadable rows (e.g. a half-written last line)."""
    latest, bad = {}, 0
    with index.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                if not (row["task"] and row["success"] in ("True", "False") and row["path"].endswith(".mp4")):
                    raise ValueError(row)
                latest[row["task"], int(row["seed"])] = row
            except (AttributeError, KeyError, TypeError, ValueError):
                bad += 1
    return latest, bad


def build(root=ROOT):
    root = Path(root)
    index = root / "index.csv"
    if not index.is_file():
        sys.exit(f"no {index}: record some demonstrations first")
    latest, bad = read_latest(index)
    counts, cards, missing = {}, [], 0
    for (task, seed), row in sorted(latest.items()):
        ok = row["success"] == "True"
        outcome = "success" if ok else "failure"
        counts.setdefault(task, [0, 0])[not ok] += 1
        name = html.escape(task)
        label = f"{name} seed {seed}: {outcome}, {html.escape(row.get('cubes_correct') or '?')} cubes"
        if (root / row["path"]).is_file():
            player = f'<video controls muted playsinline preload="none" data-src="{quote(row["path"])}" aria-label="{label}"></video>'
        else:
            missing += 1
            player = "<p>video file missing</p>"
        cards.append(f'<figure data-task="{name}" data-outcome="{outcome}">{player}<figcaption>{label}</figcaption></figure>')

    total = [sum(c[i] for c in counts.values()) for i in (0, 1)]
    lines = "".join(f"<tr><th>{html.escape(t)}</th><td>{s}</td><td>{f}</td><td>{s + f}</td></tr>"
                    for t, (s, f) in [*counts.items(), ("all", total)])
    summary = f"<table><tr><th>task</th><th>success</th><th>failure</th><th>total</th></tr>{lines}</table>"
    if bad or missing:
        summary += f"<p>Warning: {bad} unreadable CSV rows skipped, {missing} video files missing.</p>"
    parts = {"SUMMARY": summary, "CARDS": "\n".join(cards),
             "TASKS": "".join(f"<option>{html.escape(t)}</option>" for t in counts)}
    # one pass, so a placeholder appearing inside CSV text is never expanded
    page = re.sub("@(SUMMARY|TASKS|CARDS)@", lambda m: parts[m[1]], PAGE)
    tmp = root / ".index.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, root / "index.html")
    print(f"{root / 'index.html'}: {len(cards)} episodes, {bad} bad rows, {missing} missing videos")


def _selftest():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        evil = '</script>"@CARDS@'
        rows = [  # seed, task, success, path
            (7, "sort", False, "sort/failure/seed_0007.mp4"),
            (8, "sort", False, "sort/failure/seed_0008.mp4"),
            (7, "stack", True, "stack/success/seed_0007.mp4"),
            (9, evil, True, "x y/seed_0009.mp4"),
            (7, "sort", True, "sort/success/seed_0007.mp4"),  # re-run flips the outcome; the old file stays on disk
        ]
        with (root / "index.csv").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["seed", "task", "success", "cubes_correct", "red", "frames", "path"])
            for seed, task, ok, path in rows:
                out.writerow([seed, task, ok, 3 if ok else 1, ok, 30, path])
                if seed != 8:  # seed 8 has no file
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).touch()
            f.write("10,sort,Tr")  # half-written row
        build(root)
        page = (root / "index.html").read_text(encoding="utf-8")
        for task, s, f in (("sort", 1, 1), ("stack", 1, 0), (html.escape(evil), 1, 0), ("all", 3, 1)):
            assert f"<tr><th>{task}</th><td>{s}</td><td>{f}</td><td>{s + f}</td></tr>" in page, task
        assert page.count("<figure ") == 4 and page.count("<video ") == 3
        assert "sort/success/seed_0007.mp4" in page and "sort/failure/seed_0007.mp4" not in page
        assert 'data-src="x%20y/seed_0009.mp4"' in page
        assert page.count("</script>") == 1 and "1 unreadable CSV rows skipped, 1 video files missing" in page
        if shutil.which("node"):
            js = root / "page.js"
            js.write_text(page.split("<script>")[1].split("</script>")[0])
            subprocess.run(["node", "--check", str(js)], check=True)
        else:
            print("node not found: JavaScript not syntax-checked")
    print("gallery self-test OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        _selftest()
    else:
        build(*sys.argv[1:2])
