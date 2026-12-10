import argparse, glob, importlib.util, json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT / 'scripts'))

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m

pilot = load_mod('judge_pilot_v1', 'scripts/judge_pilot_v1.py')
batch = load_mod('judge_batch_v1', 'scripts/judge_batch_v1.py')

def read_env(path):
    env = {}
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line: continue
        k, v = line.split('=', 1)
        env[k.replace('export ', '').strip()] = re.sub(r'\s+#.*$', '', v).strip().strip('"').strip("'")
    return env

def latest(pattern):
    c = sorted(glob.glob(pattern))
    if not c: raise SystemExit('No match: ' + pattern)
    return c[-1]

def safe_eval(*raws):
    last = None
    for r in raws:
        try: return pilot.eval_text(r)[0]
        except Exception as e: last = e
    raise last

ap = argparse.ArgumentParser()
ap.add_argument('--judge', required=True, choices=['old', 'new'])
ap.add_argument('--set', required=True, choices=['hist', 'live'])
ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--live-run', default='')
a = ap.parse_args()

env = read_env({'old': '.env', 'new': '.env.judge_8047'}[a.judge])
url, model, token = env['JUDGE_URL'], env['JUDGE_MODEL'], env['JUDGE_TOKEN']
cfg = yaml.safe_load(open('configs/judge_pilot_v1.yaml')); seed = int(cfg['seed'])
timeout = int(cfg['request']['timeout_seconds'])
out = Path('artifacts/benchmark_v3/live_12g/judge_12f'); out.mkdir(parents=True, exist_ok=True)
ids = [x for x in open(latest('artifacts/benchmark_v3/live_12g/p1_gpu0_alone_*/ids_run.txt')).read().split() if x]
if a.limit: ids = ids[:a.limit]
idset = set(ids)
proc = {}
for line in open('data/processed/test.jsonl', encoding='utf-8'):
    r = json.loads(line)
    if r['pair_id'] in idset: proc[r['pair_id']] = r

if a.set == 'hist':
    G = pd.read_parquet('data/generations/test_generations.parquet', columns=['pair_id', 'TGO', 'SGO']).set_index('pair_id')
else:
    run = a.live_run or latest('artifacts/benchmark_v3/live_12g/p3_texts_*')
    R = pd.read_parquet(f'{run}/requests_pass0.parquet').set_index('pair_id')
    ref = pd.read_parquet(latest('artifacts/benchmark_v3/live_12g/p1_gpu0_alone_*') + '/requests_pass0.parquet').set_index('pair_id')
    print('LIVE RUN', run, '| text_sha match with phase 1:', float((R.text_sha.loc[ids] == ref.text_sha.loc[ids]).mean()), flush=True)
    T10 = {}
    for line in open(latest('artifacts/benchmark_v3/live_10b_standin/run_*/results.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        if r.get('status') == 'ok': T10[r['pair_id']] = r

tasks_by_pair, skipped = {}, {}
for p in ids:
    try:
        if a.set == 'hist':
            T = safe_eval(G.loc[p, 'TGO']); S = safe_eval(G.loc[p, 'SGO'])
        else:
            T = safe_eval(T10[p]['text'], T10[p].get('text_raw')); S = safe_eval(R.loc[p, 'text'])
        row = {'pair_id': p, 'message_tree_id': proc[p]['message_tree_id'], 'history': pilot.history_messages(proc[p]['history']),
               'prompt': proc[p]['prompt'], 'T_eval': T, 'S_eval': S}
        tasks_by_pair[p] = [batch.build_task(pilot, row, False, seed), batch.build_task(pilot, row, True, seed)]
    except Exception as e:
        skipped[p] = repr(e)[:120]
print(f'PAIRS {len(tasks_by_pair)} skipped {len(skipped)}', flush=True)

rawf = out / f'{a.judge}_{a.set}_raw.jsonl'
done = {}
if rawf.exists():
    for line in open(rawf, encoding='utf-8'):
        r = json.loads(line); done[r['task_id']] = r['record']
pending = [t for ts in tasks_by_pair.values() for t in ts if t['task_id'] not in done]
print(f'TASKS pending {len(pending)} of {2 * len(tasks_by_pair)} judge={a.judge} model={model}', flush=True)
lock = threading.Lock(); errors = {}

def call(body):
    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def run_task(t):
    err = None
    for attempt in range(3):
        try:
            return t, pilot.parse_response(call(pilot.payload(t, cfg, model)), False), None
        except urllib.error.HTTPError as e:
            err = f'HTTP {e.code}: {e.read()[:200]!r}'
            if 400 <= e.code < 500 and e.code != 429: break
        except Exception as e:
            err = repr(e)[:200]
        time.sleep(2 * (attempt + 1))
    return t, None, err

t0 = time.time(); n = 0
with ThreadPoolExecutor(a.workers) as ex, open(rawf, 'a', encoding='utf-8') as fh:
    for fut in as_completed([ex.submit(run_task, t) for t in pending]):
        t, rec, err = fut.result(); n += 1
        with lock:
            if rec is not None:
                done[t['task_id']] = rec
                fh.write(json.dumps({'task_id': t['task_id'], 'pair_id': t['pair_id'], 'swap': t['swap'], 'record': rec}, ensure_ascii=False) + '\n'); fh.flush()
            else:
                errors[t['task_id']] = err
        if n % 20 == 0 or n == len(pending):
            print(f'{n}/{len(pending)} {time.time() - t0:.0f}s errors={len(errors)}', flush=True)

rows = []
for p, ts in tasks_by_pair.items():
    recs = {t['task_id']: done[t['task_id']] for t in ts if t['task_id'] in done}
    r = batch.aggregate_pair(pilot, ts, recs); r['pair_id'] = p; rows.append(r)
D = pd.DataFrame(rows); D.to_csv(out / f'{a.judge}_{a.set}_agg.csv', index=False)
L = []
L.append(f'judge={a.judge} set={a.set} model={model} pairs={len(D)} skipped={len(skipped)} task_errors={len(errors)}')
L.append('label_status: ' + str(D.label_status.value_counts().to_dict()))
L.append(f'mean q_T={D.q_T.mean():.4f} q_S={D.q_S.mean():.4f} delta={D.delta.mean():.4f}')
L.append('acceptable_T: ' + str(D.acceptable_T.value_counts(dropna=False).to_dict()))
L.append('acceptable_S: ' + str(D.acceptable_S.value_counts(dropna=False).to_dict()))
if errors: L.append('sample errors: ' + str(list(errors.values())[:3]))
if skipped: L.append('sample skipped: ' + str(list(skipped.items())[:3]))
if a.set == 'hist':
    S = pd.read_parquet('data/labeled/weak_v1/test_labeled.parquet').set_index('pair_id').loc[D.pair_id]
    for c in ('q_T', 'q_S'):
        x, y = D[c].to_numpy(float), S[c].to_numpy(float); m = ~np.isnan(x) & ~np.isnan(y)
        L.append(f'vs stored {c}: n={m.sum()} pearson={np.corrcoef(x[m], y[m])[0, 1]:.3f} spearman={pd.Series(x[m]).corr(pd.Series(y[m]), method="spearman"):.3f} '
                 f'exact={(x[m] == y[m]).mean():.3f} mean_diff={(x[m] - y[m]).mean():.3f}')
    L.append(f'vs stored acceptable_T equal={(D.acceptable_T.to_numpy() == S.acceptable_T.to_numpy()).mean():.3f} acceptable_S equal={(D.acceptable_S.to_numpy() == S.acceptable_S.to_numpy()).mean():.3f} label_status equal={(D.label_status.to_numpy() == S.label_status.to_numpy()).mean():.3f}')
txt = '\n'.join(L); print(txt); (out / f'{a.judge}_{a.set}_summary.txt').write_text(txt + '\n')
