import hashlib, json, os, time
from datetime import datetime, timezone
from pathlib import Path
os.environ["HF_HOME"] = os.path.expanduser("~/envs/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OPENAI_API_KEY", "unused-bert-router-only")
import importlib.metadata as md
import numpy as np, pandas as pd, torch
from routellm.routers.routers import BERTRouter

ROOT = Path.cwd()
SNAP = "86237e3df400762178ea98379477b8296e66d5e4"
CKPT = Path(os.path.expanduser(f"~/envs/hf_cache/hub/models--routellm--bert_gpt4_augmented/snapshots/{SNAP}"))
RUN = ROOT / "artifacts/baselines/routellm/run_20261206T165534Z"
LIVE = ROOT / "artifacts/benchmark_v3/live_10a/run_20261129T084141_407030Z"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
out = ROOT / "artifacts/baselines/routellm_latency" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
out.mkdir(parents=True, exist_ok=False); log = []
def say(s=""):
    print(s, flush=True); log.append(str(s))
lab = pd.read_parquet(ROOT / "data/labeled/weak_v1/test_labeled.parquet", columns=["pair_id", "train_eligible"])
ids = lab[lab.train_eligible.astype(bool)].pair_id.tolist(); assert len(ids) == 1975
gen = pd.read_parquet(ROOT / "data/generations/test_generations.parquet", columns=["pair_id", "prompt"]).set_index("pair_id").loc[ids]
texts = gen.prompt.fillna("").astype(str).tolist()
saved = pd.read_parquet(RUN / "test_strong_win_rate.parquet").set_index("pair_id").loc[ids].strong_win_rate.to_numpy()
router = BERTRouter(str(CKPT)); router.model.eval(); tok, model = router.tokenizer, router.model

def one(text):
    t0 = time.perf_counter()
    enc = tok([text], return_tensors="pt", padding=True, truncation=True)
    t1 = time.perf_counter()
    with torch.no_grad():
        p = torch.softmax(model(**enc).logits.double(), dim=-1)
    s = float((1 - p[:, -2:].sum(dim=1))[0])
    t2 = time.perf_counter()
    return s, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3, int(enc["input_ids"].shape[1])

rows, info = [], []
for nth in [16, 4]:
    torch.set_num_threads(nth)
    for t in texts[:20]: one(t)
    for ps in [1, 2]:
        la0 = os.getloadavg()
        for i, t in enumerate(texts):
            s, a, b, c, n_tok = one(t)
            rows.append((ids[i], nth, ps, a, b, c, n_tok, s))
            if i % 500 == 0: print(nth, ps, i, flush=True)
        info.append({"threads": nth, "pass": ps, "loadavg_before": la0, "loadavg_after": os.getloadavg()})
R = pd.DataFrame(rows, columns=["pair_id", "threads", "pass", "tokenize_ms", "forward_ms", "total_ms", "n_tokens", "score"])
R.to_csv(out / "per_request.csv", index=False)

def q(x):
    return pd.Series({"mean": x.mean(), "p50": np.percentile(x, 50), "p95": np.percentile(x, 95), "p99": np.percentile(x, 99), "max": x.max()})
pd.set_option("display.width", 200)
S = R.groupby(["threads", "pass"])["total_ms"].apply(q).unstack().reset_index(); S.to_csv(out / "summary_total.csv", index=False)
P = R.groupby(["threads", "pass"])[["tokenize_ms", "forward_ms", "total_ms"]].agg(["mean", "median"]); P.to_csv(out / "summary_parts.csv")
d = np.abs(R[(R.threads == 16) & (R["pass"] == 1)].score.to_numpy() - saved).max()
r16 = R[R.threads == 16]
say("== RouteLLM BERT router, batch 1, CPU (ms per request, 1975 eligible test prompts)"); say(S.round(2).to_string(index=False))
say("\n== parts"); say(P.round(2).to_string())
say(f"\nmax |score batch1 - saved score| = {d:.3e}; spearman(total_ms, n_tokens) = {r16.total_ms.corr(r16.n_tokens, method='spearman'):.3f}; n_tokens mean/p95 = {r16.n_tokens.mean():.1f}/{np.percentile(r16.n_tokens, 95):.0f}")
say("loadavg: " + json.dumps(info))
rq = pd.read_parquet(LIVE / "requests.parquet").set_index("pair_id").loc[ids]
ours = pd.DataFrame({"base_ms": rq.base_ms, "embedding_ms": rq.embedding_ms, "uncertainty_ms": rq.uncertainty_ms, "scoring_ms": rq.scoring_ms, "generation_ms": rq.generation_ms})
ours["BE_prompt_only"] = ours.base_ms + ours.embedding_ms; ours["BEU_prompt_only"] = ours.BE_prompt_only + ours.uncertainty_ms
O = ours.apply(q).T; O.to_csv(out / "ours_live_10a_stage_latency.csv")
say("\n== our stages from live 10A requests.parquet (GPU, ms)"); say(O.round(2).to_string())
json.dump({"experiment": "12D-latency", "routellm": md.version("routellm"), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(),
           "threads_tested": [16, 4], "warmup": 20, "passes": 2, "batch_size": 1, "input": "prompt only (history not used)", "loadavg": info, "max_abs_score_diff_vs_saved": float(d),
           "inputs": {"test_generations": sha(ROOT / "data/generations/test_generations.parquet"), "saved_scores": sha(RUN / "test_strong_win_rate.parquet"), "live_requests": sha(LIVE / "requests.parquet")},
           "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
(out / "SEND_BACK.txt").write_text("\n".join(log) + "\n"); say("\nRUN: " + str(out))
