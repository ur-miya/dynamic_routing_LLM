import glob, os, re
import numpy as np, pandas as pd

ROOT = 'artifacts/benchmark_v3/live_12g'
OUT = f'{ROOT}/analysis_12g'
os.makedirs(OUT, exist_ok=True)
lines = []

def P(s=''):
    print(s)
    lines.append(str(s))

def T(df, **kw):
    P(df.to_string(float_format=lambda x: f'{x:.4g}', **kw))
    P()

LAB = {'p1_gpu0_alone': 'P1_GPU0solo', 'p2_gpu0_conc': 'P2_GPU0', 'p2_gpu3_shared': 'P2_GPU3'}
dirs = []
for d in sorted(glob.glob(f'{ROOT}/p[12]_*')):
    m = re.match(r'(.+?)_(\d{8}T\d{6})_', os.path.basename(d))
    if m and os.path.isdir(d) and m.group(1) in LAB:
        dirs.append((d, m.group(1), m.group(2)))
first = {}
for d, t, s in dirs:
    first[t] = min(first.get(t, s), s)

R, PR = [], []
for d, t, s in dirs:
    lab = LAB[t] + ('' if t.startswith('p1') else '_' + ('A' if s == first[t] else 'B'))
    for f in sorted(glob.glob(f'{d}/requests_pass*.parquet')):
        x = pd.read_parquet(f); x['run'] = lab; R.append(x)
    for f in sorted(glob.glob(f'{d}/policy_runs_pass*.parquet')):
        x = pd.read_parquet(f); x['run'] = lab; PR.append(x)
R = pd.concat(R, ignore_index=True)
PR = pd.concat(PR, ignore_index=True)
PR = PR.merge(R.drop_duplicates(['run', 'pass'])[['run', 'pass', 'seed']], on=['run', 'pass'])

RUNS = R[['run', 'pass', 'seed']].drop_duplicates().sort_values(['seed', 'run', 'pass']).values.tolist()

def get(run, ps):
    return R[(R.run == run) & (R['pass'] == ps)].set_index('pair_id')

REF = {42: get('P1_GPU0solo', 0), 43: get('P1_GPU0solo', 2)}
ST = ['generation_ms', 'uncertainty_ms', 'scoring_ms', 'embedding_ms', 'base_ms']

P('== 0. Run inventory')
T(pd.DataFrame(RUNS, columns=['run', 'pass', 'seed']), index=False)

P('== 1. Determinism vs reference (P1 solo pass0 for seed 42, pass2 for seed 43)')
rows = []
for run, ps, sd in RUNS:
    ref = REF[sd]
    g = get(run, ps).loc[ref.index]
    rows.append(dict(run=run, pas=ps, seed=sd,
                     text_eq=(g.text_sha == ref.text_sha).mean(),
                     ids_eq=(g.ids_sha == ref.ids_sha).mean(),
                     out_tok_eq=(g.output_tokens == ref.output_tokens).mean(),
                     finish_eq=(g.finish_reason == ref.finish_reason).mean(),
                     len_share=(g.finish_reason == 'length').mean(),
                     hist_eq=g.text_identical_to_historical.mean(),
                     score_diff=g.direct_score_max_abs_diff.max()))
T(pd.DataFrame(rows), index=False)

P('== 2. Seed 42 vs seed 43 and truncated requests')
a = REF[42]
b = REF[43].loc[a.index]
la = set(a.index[a.finish_reason == 'length'])
lb = set(b.index[b.finish_reason == 'length'])
P(f'text_eq seed42 vs seed43 = {(a.text_sha == b.text_sha).mean():.4f}')
P(f'length-set sizes {len(la)} / {len(lb)}; intersection {len(la & lb)}; union {len(la | lb)}')
P(f'output_tokens rank corr = {a.output_tokens.rank().corr(b.output_tokens.rank()):.3f}; median |delta tokens| = {(a.output_tokens - b.output_tokens).abs().median():.0f}')
nl = list(set(a.index) - la)
P(f'hist text identical: length-set {a.loc[list(la), "text_identical_to_historical"].mean():.3f}; non-length {a.loc[nl, "text_identical_to_historical"].mean():.3f}')
P()

P('== 3. Paired per-request latency ratio vs reference (same texts)')
rows = []
for run, ps, sd in RUNS:
    if run == 'P1_GPU0solo' and ps in (0, 2):
        continue
    ref = REF[sd]
    g = get(run, ps).loc[ref.index]
    for s in ST:
        r = g[s] / ref[s]
        rows.append(dict(run=run, pas=ps, seed=sd, stage=s, med_ratio=r.median(), p5=r.quantile(.05),
                         p95=r.quantile(.95), med_abs_pct=(r - 1).abs().median() * 100,
                         rank_corr=g[s].rank().corr(ref[s].rank())))
D = pd.DataFrame(rows)
D.to_csv(f'{OUT}/paired_latency.csv', index=False)
T(D[D.stage != 'base_ms'], index=False)

P('== 4. Decode speed: generation_ms ~ output_tokens')
rows = []
for run, ps, sd in RUNS:
    g = get(run, ps)
    k, c = np.polyfit(g.output_tokens, g.generation_ms, 1)
    rows.append(dict(run=run, pas=ps, seed=sd, ms_per_token=k, intercept_ms=c,
                     r2=np.corrcoef(g.output_tokens, g.generation_ms)[0, 1] ** 2))
T(pd.DataFrame(rows), index=False)

P('== 5. Stage shares and memory')
rows = []
for run, ps, sd in RUNS:
    g = get(run, ps)
    m = g[ST].mean()
    rows.append(dict(run=run, pas=ps, seed=sd, total_ms=m.sum(), gen_ms=m.generation_ms,
                     unc_pct=m.uncertainty_ms / m.generation_ms * 100,
                     score_pct=m.scoring_ms / m.generation_ms * 100,
                     emb_base_pct=(m.embedding_ms + m.base_ms) / m.generation_ms * 100,
                     peak_gib_mean=g.peak_alloc_gib.mean(), peak_gib_max=g.peak_alloc_gib.max()))
T(pd.DataFrame(rows), index=False)

P('== 6. Policy-level counts (P1 pass0) and student_side_ms by run (seed 42)')
PR['family'] = PR.policy_id.str.split('__').str[0]
base = PR[(PR.run == 'P1_GPU0solo') & (PR['pass'] == 0)]
cc = [c for c in PR.columns if c.startswith('calls_')] + ['student_needed', 'teacher']
T(base.groupby('family')[cc].mean())
s42 = PR[(PR.seed == 42) & ~((PR.run == 'P1_GPU0solo') & (PR['pass'] == 1))]
T(s42.pivot_table(index='family', columns='run', values='student_side_ms', aggfunc='mean'))

open(f'{OUT}/SEND_BACK_12g_analysis.txt', 'w').write('\n'.join(lines))
P(f'WROTE {OUT}/SEND_BACK_12g_analysis.txt')
