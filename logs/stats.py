import csv, json, re, collections as C
P='/home/sakomoto/code-red-rev'; S='/tmp/claude-1000/s/903261052700/scratchpad'; NM='not measured'
COL=('red','blue','yellow')
J=lambda f: json.load(open(f'{P}/sim/{f}'))
def logline(f):
    m=re.search(r'EXPERT task=(\w+) episodes=(\d+) full_success=(\d+) cubes=(\d+)/(\d+)(?: first_try=(\d+))?',open(f,errors='replace').read())
    return m.groups()
RUNS=[('early_sort','sort','expert_sort_9000.json',f'{S}/rec0.log','early script (expert.orig.py, inferred)'),
      ('video_sort','sort','front_sort_9000_1213_215933.json',f'{S}/full.log','sim/record_front.py'),
      ('early_stack','stack','expert_stack_9000.json',f'{S}/stack0.log','early script (expert.orig.py, inferred); no bins')]
def stage(d,ok):  # same rule as sim/analyse.py
    if ok: return 'ok'
    if not d['lifted']: return 'not lifted'
    return 'lost or short while carrying' if max(map(abs,d['miss']))>0.05 else 'bad release or knocked out later'
lay=J('layouts.json')['layouts']
rows=[]; runs={}
for run,task,f,log,script in RUNS:
    R=J(f); runs[run]=R
    g=logline(log)
    assert g[0]==task and int(g[1])==len(R)==16
    assert int(g[2])==sum(r['success'] for r in R) and int(g[3])==sum(r['cubes_correct'] for r in R) and g[4]=='48'
    for r in R:
        assert sum(r['per_cube'].values())==r['cubes_correct'] and r['success']==(r['cubes_correct']==3) and r['task']==task
        row=dict(run=run,task=task,script=script,source_file='sim/'+f,seed=r['seed'],success=r['success'],cubes_correct=r['cubes_correct'])
        row.update({c:r['per_cube'][c] for c in COL})
        front='attempts' in r
        for c in COL:
            row['hand_'+c]=r['detail'][c]['hand'] if not front else NM
        if front:
            assert r['events']==[] and r['cubes_present']==3
            row.update(attempts=r['attempts'],first_try=r['success'] and r['attempts']<=3,steps=r['steps'],duration_s=r['steps']/20)
        else: row.update(attempts=NM,first_try=NM,steps=NM,duration_s=NM)
        for i,c in enumerate(COL):
            if not front: s=stage(r['detail'][c],r['per_cube'][c])
            elif r['per_cube'][c]: s='ok'
            else:
                q=r['final']['cube_'+c]; st=r['start'][i]
                d=((q[0]-st[0])**2+(q[1]-st[1])**2)**.5
                bins={col:(-x,y) for col,x,y in lay[str(r['seed'])]['bins']}
                inb=[k for k,(x,y) in bins.items() if abs(q[0]-x)<0.05 and abs(q[1]-y)<0.05]
                if inb and inb[0]!=c: s='in wrong-colour bin'
                elif inb: s='inside own bin footprint but failed height check'
                elif d<0.01: s='still at start (moved < 1 cm)'
                else: s='displaced, not in any bin'
            row['outcome_'+c]=s
        rows.append(row)
assert logline(f'{P}/sim/expert.log')[2:4]==('4','26')
idx={int(r['seed']):r for r in csv.DictReader(open(f'{P}/videos/index.csv'))}
assert len(idx)==16
for r in runs['video_sort']:
    i=idx[r['seed']]
    assert i['success']==str(r['success']) and all(i[c]==str(r['per_cube'][c]) for c in COL)
assert int(logline(f'{S}/full.log')[5])==sum(x['first_try'] is True for x in rows)==3
assert 'NameError' in open(f'{S}/e1.log',errors='replace').read()
with open(f'{P}/stats.csv','x',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

pc=lambda k,n: f'{k}/{n} ({100*k/n:.0f}%)'
by={run:[x for x in rows if x['run']==run] for run,*_ in RUNS}
order=['early_sort','video_sort','early_stack']
head='| | early sort | video sort (current video version) | early stack (**table without bins**) |\n|---|---|---|---|\n'
def line(label,fn): return f'| {label} | '+' | '.join(fn(by[k]) for k in order)+' |\n'
t=head+line('full-success episodes',lambda R:pc(sum(x['success'] for x in R),len(R)))
t+=line('cubes correct',lambda R:pc(sum(x['cubes_correct'] for x in R),3*len(R)))
for c in COL: t+=line(c,lambda R,c=c:pc(sum(x[c] for x in R),len(R)))
for h,n in (('L','left hand (cubes)'),('R','right hand (cubes)')):
    def hand(R,h=h):
        v=[x[c] for x in R for c in COL if x['hand_'+c]==h]
        return pc(sum(v),len(v)) if v else NM
    t+=line(n,hand)
t+=line('first-try full successes',lambda R:NM if R[0]['first_try']==NM else pc(sum(x['first_try'] for x in R),len(R)))
def att(R):
    if R[0]['attempts']==NM: return NM
    a=[x['attempts'] for x in R]; return f'{sum(a)} total, mean {sum(a)/len(a):.2f}, range {min(a)}-{max(a)} (cap 6)'
t+=line('pick attempts per episode',att)
def dur(sel):
    def f(R):
        if R[0]['duration_s']==NM: return NM
        d=[x['duration_s'] for x in R if sel(x)]
        return f'mean {sum(d)/len(d):.1f} s, range {min(d):.1f}-{max(d):.1f} s (n={len(d)})'
    return f
t+=line('duration, all episodes',dur(lambda x:True))
t+=line('duration, successes',dur(lambda x:x['success']))
t+=line('duration, failures',dur(lambda x:not x['success']))

def fails(run):
    n=C.Counter(x['outcome_'+c] for x in by[run] for c in COL if not x[c])
    tot=sum(n.values())
    return f'{tot} failed cubes: '+', '.join(f'{k} {v}' for k,v in n.most_common())
def hf(run):
    n=C.Counter((x['hand_'+c],x['outcome_'+c]) for x in by[run] for c in COL if not x[c])
    return ', '.join(f'{h} {s}: {v}' for (h,s),v in sorted(n.items()))
V=by['video_sort']
failed=[x for x in V if not x['success']]
cap=sum(x['attempts']==6 for x in failed)
dist=C.Counter(x['cubes_correct'] for x in V)
md=f'''# Cube sorting and stacking: statistics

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
| current `sim/expert.py` | {NM} | {NM} | latest grasp change (offset y 0.17, yaw 20) | only attempt on record crashed (`e1.log`, `NameError: start_xy`) |

The early rows are the order of the 26/48 and 13/16 runs by log time; `sim/expert.log` is the earliest of them.

## Results

{t}
Video sort, cubes correct per episode: '''+', '.join(f'{k} of 3 in {dist[k]} episodes' for k in sorted(dist,reverse=True))+f'''.

## Failures (per failed cube)

- **Early sort:** {fails('early_sort')}. By hand: {hf('early_sort')}.
- **Video sort:** {fails('video_sort')}. {cap} of {len(failed)} failed episodes used all 6 attempts.
- **Early stack:** {fails('early_stack')}. By hand: {hf('early_stack')}.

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

Log files named without a folder are in `{S}/` (temporary storage: copy them if they must be kept).
'''
with open(f'{P}/STATS.md','x') as fh: fh.write(md)
print(md)
