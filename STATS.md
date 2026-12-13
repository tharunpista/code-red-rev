# Cube sorting and stacking: statistics

**What this measures:** a hand-written script that reads cube and bin positions from the simulator, driving a Unitree G1 in Isaac Sim.
It is **not** a trained model, not the `bc.py` policy and not GR00T.
**Not a held-out score:** seeds 9000-9015 were also used while tuning the script.

Each run: 16 episodes (seeds 9000-9015), 3 cubes each, 48 cubes. Per-episode data: `stats.csv`.

## History of runs (in time order)

| run | full success | cubes | script | source |
|---|---|---|---|---|
| early sort | 4/16 | 26/48 | early script, no retries | `sim/expert.log`, then `rec0.log` + `sim/expert_sort_9000.json` (same totals) |
| early stack | 13/16 | 39/48 | early script; **table had no bins**, stacked at a fixed spot | `stack0.log` + `sim/expert_stack_9000.json` |
| video sort | 6/16 | 32/48 | `sim/record_front.py` | `full.log` + `sim/front_sort_9000_1213_215933.json` + `videos/index.csv` |
| current `sim/expert.py` | not measured | not measured | latest grasp change (offset y 0.17, yaw 20) | only attempt on record crashed (`e1.log`, `NameError: start_xy`) |

By log time: early sort 26/48 (`sim/expert.log`, 20:20), stack (20:34), the same 26/48 sort again (`rec0.log`, 20:48), video sort (22:17).

## Results

| | early sort | video sort (current video version) | early stack (**table without bins**) |
|---|---|---|---|
| full-success episodes | 4/16 (25%) | 6/16 (38%) | 13/16 (81%) |
| cubes correct | 26/48 (54%) | 32/48 (67%) | 39/48 (81%) |
| red | 8/16 (50%) | 11/16 (69%) | 13/16 (81%) |
| blue | 9/16 (56%) | 10/16 (62%) | 13/16 (81%) |
| yellow | 9/16 (56%) | 11/16 (69%) | 13/16 (81%) |
| left hand (cubes) | 14/25 (56%) | not measured | 20/23 (87%) |
| right hand (cubes) | 12/23 (52%) | not measured | 19/25 (76%) |
| first-try full successes | not measured | 3/16 (19%) | not measured |
| pick attempts per episode | not measured | 84 total, mean 5.25, range 3-6 (cap 6) | not measured |
| duration, all episodes | not measured | mean 82.9 s, range 58.5-94.7 s (n=16) | not measured |
| duration, successes | not measured | mean 71.5 s, range 58.5-84.5 s (n=6) | not measured |
| duration, failures | not measured | mean 89.8 s, range 85.5-94.7 s (n=10) | not measured |

Video sort, cubes correct per episode: 3 of 3 in 6 episodes, 2 of 3 in 4 episodes, 1 of 3 in 6 episodes.

## Failures (per failed cube)

- **Early sort:** 22 failed cubes: not lifted 21, lost or short while carrying 1. By hand: L lost or short while carrying: 1, L not lifted: 10, R not lifted: 11.
- **Video sort:** 16 failed cubes: displaced, not in any bin 8, still at start (moved < 1 cm) 7, inside own bin footprint but failed height check 1. 10 of 10 failed episodes used all 6 attempts.
- **Early stack:** 9 failed cubes: bad release or knocked out later 8, not lifted 1. By hand: L bad release or knocked out later: 3, R bad release or knocked out later: 5, R not lifted: 1.

Early-run stages use the rule in `sim/analyse.py` (never lifted; over 5 cm from the goal at release; otherwise bad release or knocked out).
The video run did not record stages, so its classes come from final positions against start positions and `sim/layouts.json`
(inside a bin = within 5 cm of its centre in x and y). They do not say whether a cube was ever lifted.

## Limits

- Scripted expert with simulator state. No camera-based or learned control is measured here.
- Tuning seeds, so no held-out score. Small sample: 16 episodes per run.
- The latest grasp change in `sim/expert.py` has **no full-run score**. 32/48 belongs to the video version only.
- `record_front.py` was edited (22:38 file time) after its run ended (22:17), so the exact code that ran is not preserved. The attribution rests on `README.md`, the `front_` output name, and unchanged grasp/success lines against the 21:46 snapshot `expert_now.py`.
- Which script produced the early runs is inferred from the matching output format of `expert.orig.py`; the runs did not record it.
- Success checks differ between the early and video scripts, so 26/48 to 32/48 is not a pure like-for-like comparison.
- Durations are simulated time (steps / 20 Hz) until the script stopped, which for failures means until it gave up. They are not wall-clock times. The `frames` column in `videos/index.csv` is the batch video length, not episode length.
- "First try" = full success using no more than one attempt per cube.
- Not counted: `probe*.log` / `p*.json` (grasp tuning), and the live window (`live.log`, no finished result).

Log files named without a folder are in `/tmp/claude-1000/s/903261052700/scratchpad/` (temporary storage: copy them if they must be kept).
