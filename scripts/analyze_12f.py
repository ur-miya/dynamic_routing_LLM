import glob, json
import numpy as np, pandas as pd
from pathlib import Path

J = Path('artifacts/benchmark_v3/live_12g/judge_12f')
lines = []
def P(s=''):
    print(s); lines.append(str(s))
def T(df, **kw):
    P(df.to_string(float_format=lambda x: f'{x:.4f}', **kw)); P()
def latest(p):
    c = sorted(glob.glob(p))
    if not c: raise SystemExit('No match ' + p)
    return c[-1]

p3 = Path(latest('artifacts/benchmark_v3/live_12g/p3_texts_*'))
replay = Path(open('artifacts/test_replay/frozen_v3/latest_replay.txt').read().strip())
agg = {(j, s): pd.read_csv(J / f'{j}_{s}_agg.csv').set_index('pair_id') for j in ('old', 'new') for s in ('hist', 'live')}
ids = list(agg[('old', 'hist')].index)
for k, v in agg.items():
    assert set(v.index) == set(ids), k
st = pd.read_parquet('data/labeled/weak_v1/test_labeled.parquet').set_index('pair_id').loc[ids]
live = pd.read_parquet(p3 / 'policy_runs_pass0.parquet')
rep = pd.read_parquet(replay / 'test_decisions.parquet'); rep = rep[rep.pair_id.isin(ids)]
Lt = live.pivot(index='pair_id', columns='policy_id', values='teacher').loc[ids]
Rt = rep.pivot(index='pair_id', columns='policy_id', values='teacher').loc[ids, Lt.columns]
pols = list(Lt.columns); Lt = Lt.to_numpy(bool); Rt = Rt.to_numpy(bool)

def q(j, s, c): return agg[(j, s)].loc[ids, c].to_numpy(float)
sT, sS = st.q_T.to_numpy(float), st.q_S.to_numpy(float)
codes = pd.factorize(st.prompt_id)[0]; K = codes.max() + 1
rng = np.random.default_rng(42); B = 1000
W = np.stack([np.bincount(rng.integers(0, K, K), minlength=K)[codes] for _ in range(B)]).astype(float)
def boot(M):
    M = M if M.ndim == 2 else M[:, None]
    bs = (W @ M) / W.sum(1, keepdims=True)
    return M.mean(0), np.quantile(bs, .025, axis=0), np.quantile(bs, .975, axis=0)
sel = lambda f, a, b: np.where(f, a[:, None], b[:, None])

P(f'pairs={len(ids)} policies={len(pols)} prompt clusters={K} bootstrap={B} seed=42')
P('NaN counts: ' + str({f'{j}_{s}': int(agg[(j, s)][['q_T', 'q_S']].isna().sum().sum()) for j in ('old', 'new') for s in ('hist', 'live')}))
P()

P('== 1. Self-preference check: live minus historical, per judge; DiD = old minus new')
d = {}
for j in ('old', 'new'):
    d[j] = {'q_T': q(j, 'live', 'q_T') - q(j, 'hist', 'q_T'), 'q_S': q(j, 'live', 'q_S') - q(j, 'hist', 'q_S')}
    d[j]['delta'] = d[j]['q_T'] - d[j]['q_S']
rows = []
for c in ('q_T', 'q_S', 'delta'):
    for name, v in (('old', d['old'][c]), ('new', d['new'][c]), ('DiD old-new', d['old'][c] - d['new'][c])):
        e, lo, hi = boot(v); rows.append(dict(metric=c, who=name, est=e[0], lo=lo[0], hi=hi[0]))
T(pd.DataFrame(rows), index=False)

P('== 2. Judge agreement (old vs new)')
rows = []
for s in ('hist', 'live'):
    for c in ('q_T', 'q_S', 'delta'):
        a, b = agg[('old', s)].loc[ids, c].astype(float), agg[('new', s)].loc[ids, c].astype(float)
        rows.append(dict(set=s, col=c, pearson=a.corr(b), spearman=a.corr(b, method='spearman'), mean_new_minus_old=(b - a).mean()))
    for c in ('acceptable_T', 'acceptable_S', 'label_status'):
        rows.append(dict(set=s, col=c + ' equal share', pearson=float((agg[('old', s)].loc[ids, c] == agg[('new', s)].loc[ids, c]).mean())))
T(pd.DataFrame(rows), index=False)

P('== 3. Quality of 37 policies: replay (stored labels), replay and online under each judge')
Rs = sel(Rt, sT, sS)
out = []
for j in ('old', 'new'):
    qTh, qSh, qTl, qSl = q(j, 'hist', 'q_T'), q(j, 'hist', 'q_S'), q(j, 'live', 'q_T'), q(j, 'live', 'q_S')
    O, Rj, C = sel(Lt, qTl, qSl), sel(Rt, qTh, qSh), sel(Lt, qTh, qSh)
    parts = {'d_total': O - Rj, 'd_answers': O - C, 'd_decisions': C - Rj}
    est = {k: boot(v) for k, v in parts.items()}
    for i, p in enumerate(pols):
        r = dict(judge=j, policy_id=p, Q_replay_stored=Rs[:, i].mean(), Q_replay_judge=Rj[:, i].mean(), Q_online=O[:, i].mean(),
                 teacher_share_live=Lt[:, i].mean(), teacher_share_replay=Rt[:, i].mean())
        for k, (e, lo, hi) in est.items():
            r[k] = e[i]; r[k + '_lo'] = lo[i]; r[k + '_hi'] = hi[i]
        out.append(r)
Q = pd.DataFrame(out); Q['family'] = Q.policy_id.str.split('__').str[0]
Q.to_csv(J / 'policy_online_vs_replay.csv', index=False)
cols = ['Q_replay_stored', 'Q_replay_judge', 'Q_online', 'd_total', 'd_answers', 'd_decisions']
T(Q.groupby(['judge', 'family'])[cols].mean())
T(Q[Q.family.str.startswith('always')].set_index(['judge', 'policy_id'])[cols + ['d_total_lo', 'd_total_hi']])
for j in ('old', 'new'):
    x = Q[Q.judge == j]
    ex = int(((x.d_total_lo > 0) | (x.d_total_hi < 0)).sum())
    P(f'{j}: mean d_total={x.d_total.mean():.4f} d_answers={x.d_answers.mean():.4f} d_decisions={x.d_decisions.mean():.4f}; policies with CI excluding 0: {ex}/{len(x)}')
    P(f'{j}: Spearman across policies online vs replay_stored={x.Q_online.corr(x.Q_replay_stored, method="spearman"):.3f}; replay_judge vs replay_stored={x.Q_replay_judge.corr(x.Q_replay_stored, method="spearman"):.3f}')
xo, xn = Q[Q.judge == 'old'].set_index('policy_id'), Q[Q.judge == 'new'].set_index('policy_id')
P(f'Spearman across policies: online old vs online new = {xo.Q_online.corr(xn.Q_online, method="spearman"):.3f}')
P()

P('== 4. By truncation (live flags)')
T10 = {}
for line in open(latest('artifacts/benchmark_v3/live_10b_standin/run_*/results.jsonl'), encoding='utf-8'):
    r = json.loads(line)
    if r.get('status') == 'ok': T10[r['pair_id']] = r.get('finish_reason')
tlen = np.array([T10.get(p) == 'length' for p in ids])
req = pd.read_parquet(p3 / 'requests_pass0.parquet').set_index('pair_id').loc[ids]
slen = (req.finish_reason == 'length').to_numpy()
rows = []
for j in ('old', 'new'):
    for name, flag, col in (('teacher_truncated', tlen, 'q_T'), ('student_truncated', slen, 'q_S')):
        for g in (True, False):
            m = flag == g
            rows.append(dict(judge=j, group=name, truncated=g, n=int(m.sum()), hist=q(j, 'hist', col)[m].mean(), live=q(j, 'live', col)[m].mean()))
T(pd.DataFrame(rows), index=False)
open(J / 'SEND_BACK_12f_analysis.txt', 'w').write('\n'.join(lines))
P('WROTE ' + str(J / 'SEND_BACK_12f_analysis.txt'))
