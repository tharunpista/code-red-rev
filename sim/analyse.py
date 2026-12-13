"""Break expert failures into stages: never lifted / lost while carrying / placed wrong or disturbed."""
import collections
import json
import sys

rows = json.loads(open(sys.argv[1]).read())
tally = collections.Counter()
for r in rows:
    for colour, d in r["detail"].items():
        if r["per_cube"][colour]:
            stage = "ok"
        elif not d["lifted"]:
            stage = "not lifted"
        elif max(abs(v) for v in d["miss"]) > 0.05:
            stage = "lost or short while carrying"
        else:
            stage = "bad release or knocked out later"
        tally[(d["hand"], stage)] += 1
        if stage != "ok":
            print(r["seed"], colour, stage, d)
print(sorted(tally.items()))
