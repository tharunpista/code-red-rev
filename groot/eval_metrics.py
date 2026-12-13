"""Base vs fine-tuned table from per-episode JSON. Standard library only.

python eval_metrics.py BASE_DIR TUNED_DIR --data DATASET_DIR
python eval_metrics.py --self-test

Each directory holds one *.json per episode:
  {"seed": 9000, "cubes_correct": 2, "stack_success": false, "drops": 1, "time_s": 41.5}
Optional "task" (string) gives one table per task. Both directories must cover the same (task, seed) pairs.
--data (required): the LeRobot dataset (with train/ and test/); fails if an evaluation seed was recorded in it.
"""

import argparse
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path


def is_count(x):
    return type(x) is int and x >= 0


FIELDS = {
    "seed": lambda x: type(x) is int,
    "cubes_correct": is_count,
    "stack_success": lambda x: type(x) is bool,
    "drops": is_count,
    "time_s": lambda x: type(x) in (int, float) and math.isfinite(x) and x >= 0,
}


def load(folder):
    episodes = {}
    for path in sorted(Path(folder).glob("*.json")):
        ep = json.loads(path.read_text())
        bad = [k for k, ok in FIELDS.items() if not isinstance(ep, dict) or k not in ep or not ok(ep[k])]
        if bad:
            raise ValueError(f"{path}: missing or invalid {bad}")
        key = (str(ep.get("task", "")), ep["seed"])
        if key in episodes:
            raise ValueError(f"{path}: duplicate task/seed {key}")
        episodes[key] = ep
    if not episodes:
        raise ValueError(f"no *.json episodes in {folder}")
    return episodes


def dataset_seeds(data):
    return {json.loads(line)["seed"] for split in ("train", "test")
            for line in (Path(data) / split / "meta/episodes.jsonl").read_text().splitlines() if line.strip()}


def mean_sd(values):
    sd = f" ± {statistics.stdev(values):.2f}" if len(values) > 1 else ""
    return f"{statistics.fmean(values):.2f}{sd}"


def table(base_dir, tuned_dir, data=None):
    base, tuned = load(base_dir), load(tuned_dir)
    if base.keys() != tuned.keys():
        raise ValueError(f"seeds differ: only base {sorted(base.keys() - tuned.keys())}, "
                         f"only fine-tuned {sorted(tuned.keys() - base.keys())}")
    if data:
        seen = sorted({seed for _, seed in base} & dataset_seeds(data))
        if seen:
            raise ValueError(f"evaluation seeds were also recorded in {data}: {seen}")
    out = []
    for task in sorted({t for t, _ in base}):
        keys = [k for k in base if k[0] == task]
        n = len(keys)
        out += [f"{task or 'all episodes'}, N = {n} seeds", "",
                "| metric | base | fine-tuned | fine-tuned - base |", "|---|---|---|---|"]
        for label, field in (("cubes correct", "cubes_correct"), ("stack success", "stack_success"),
                             ("drops", "drops"), ("time (s)", "time_s")):
            a, b = [base[k][field] for k in keys], [tuned[k][field] for k in keys]
            diff = statistics.fmean(y - x for x, y in zip(a, b))
            if field == "stack_success":
                cells = [f"{sum(v)}/{n} ({100 * sum(v) / n:.0f}%)" for v in (a, b)] + [f"{100 * diff:+.0f} pts"]
            else:
                cells = [mean_sd(a), mean_sd(b), f"{diff:+.2f}"]
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def write(name, rows):
            (tmp / name).mkdir()
            for i, (seed, cubes, stack, drops, time_s) in enumerate(rows):
                (tmp / name / f"{i}.json").write_text(json.dumps(dict(
                    seed=seed, cubes_correct=cubes, stack_success=stack, drops=drops, time_s=time_s)))
            return tmp / name

        base = write("base", [(1, 0, False, 2, 60), (2, 1, False, 1, 50)])
        tuned = write("tuned", [(2, 3, True, 0, 30), (1, 2, False, 1, 40)])  # file order differs from seed order
        text = table(base, tuned)
        for row in ("N = 2 seeds", "| cubes correct | 0.50 ± 0.71 | 2.50 ± 0.71 | +2.00 |",
                    "| stack success | 0/2 (0%) | 1/2 (50%) | +50 pts |", "| time (s) | 55.00 ± 7.07 | 35.00 ± 7.07 | -20.00 |"):
            assert row in text, (row, text)

        for split, seed in (("train", 2), ("test", 8)):
            (tmp / "data" / split / "meta").mkdir(parents=True)
            (tmp / "data" / split / "meta/episodes.jsonl").write_text(json.dumps({"seed": seed}) + "\n")
        for name, args in (("unpaired", (base, write("short", [(1, 0, False, 0, 1)]))),
                           ("duplicate", (base, write("dup", [(1, 0, False, 0, 1)] * 2))),
                           ("type", (base, write("type", [(1, 0, "false", 0, 1), (2, 0, False, 0, 1)]))),
                           ("leak", (base, tuned, tmp / "data"))):
            try:
                table(*args)
            except ValueError:
                continue
            raise AssertionError(f"accepted: {name}")
    print("self-test OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("base")
        ap.add_argument("tuned")
        ap.add_argument("--data", required=True)
        args = ap.parse_args()
        try:
            print(table(args.base, args.tuned, args.data))
        except (ValueError, OSError, KeyError) as exc:
            sys.exit(f"eval_metrics: {exc}")
