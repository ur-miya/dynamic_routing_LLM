import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.cwd()
FZ = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
RPL = ROOT / "artifacts/test_replay/frozen_v3/replay_20261126T175353_373510Z/test_decisions.parquet"
RL = ROOT / "artifacts/baselines/routellm/run_20261206T165534Z"
LAB = ROOT / "data/labeled/weak_v1/test_labeled.parquet"
AF = ROOT / "data/features/answer_features_test.parquet"
GEN = ROOT / "data/generations/test_generations.parquet"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
out = ROOT / "artifacts/analysis/12E" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ"); out.mkdir(parents=True, exist_ok=False)
log = []
def say(s=""):
    print(s, flush=True); log.append(str(s))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40)

pol = pd.DataFrame(json.load(open(FZ))["policies"])[["policy_id", "method", "budget_reference"]]
lab_all = pd.read_parquet(LAB); lab = lab_all[lab_all.train_eligible.astype(bool)].set_index("pair_id")
pairs = lab.index.to_numpy(); n = len(pairs); assert n == 1975
dec = pd.read_parquet(RPL)
P = {pid: g.set_index("pair_id").loc[pairs].teacher.to_numpy(bool) for pid, g in dec.groupby("policy_id")}; assert len(P) == 37
meta = {r.policy_id: (r.method, float(r.budget_reference)) for r in pol.itertuples()}
sc = pd.read_parquet(RL / "test_strong_win_rate.parquet").set_index("pair_id").loc[pairs, "strong_win_rate"].to_numpy()
for b, thr in json.loads((RL / "thresholds.json").read_text())["thresholds_from_val"].items():
    name = f"routellm_bert__{float(b):.2f}"; P[name] = sc >= thr; meta[name] = ("routellm_bert", float(b))
LEARNED = list(P)

qT = lab.q_T.to_numpy(float); qS = lab.q_S.to_numpy(float); Dj = qT - qS
plen = pd.read_parquet(GEN, columns=["pair_id", "prompt"]).set_index("pair_id").loc[pairs].prompt.fillna("").str.len().to_numpy()
for s in [0.1, 0.2, 0.3, 0.5, 0.8]:
    k = int(round(s * n))
    for nm, order in [("prompt_len_desc", np.argsort(-plen, kind="stable")), ("prompt_len_asc", np.argsort(plen, kind="stable")), ("oracle_judge", np.argsort(-Dj, kind="stable"))]:
        t = np.zeros(n, bool); t[order[:k]] = True; pid = f"{nm}__{s:.2f}"; P[pid] = t; meta[pid] = (nm, s)

af = pd.read_parquet(AF).set_index("pair_id").loc[pairs]
MET = {"bertscore_f1": ("tgo_bertscore_f1", "sgo_bertscore_f1"), "meteor": ("tgo_meteor", "sgo_meteor"),
       "rougeL_f1": ("tgo_rougeL_f1", "sgo_rougeL_f1"), "rouge1_f1": ("tgo_rouge1_f1", "sgo_rouge1_f1")}
DELTA = {"judge": Dj}
for k, (ct, cs) in MET.items(): DELTA[k] = af[ct].to_numpy(float) - af[cs].to_numpy(float)
VALID = {k: np.isfinite(v) for k, v in DELTA.items()}
say("== judge-free metrics vs judge (eligible test, " + str(n) + " rows)")
agree = []
for k, (ct, cs) in MET.items():
    v = VALID[k]; d = DELTA[k][v]; j = Dj[v]
    agree.append({"metric": k, "valid_rows": int(v.sum()), "mean_teacher": af[ct].to_numpy(float)[v].mean(), "mean_student": af[cs].to_numpy(float)[v].mean(),
                  "mean_delta": d.mean(), "share_delta_gt0": (d > 0).mean(), "spearman_with_judge_delta": pd.Series(d).corr(pd.Series(j), method="spearman"),
                  "sign_agreement_with_judge": ((d > 0) == (j > 0)).mean()})
AG = pd.DataFrame(agree); AG.to_csv(out / "metric_vs_judge.csv", index=False); say(AG.round(4).to_string(index=False))

cl = pd.factorize(lab.prompt_id.astype(str))[0]; members = [np.flatnonzero(cl == c) for c in range(cl.max() + 1)]
brng = np.random.default_rng(11)
boots = [np.concatenate([members[c] for c in brng.integers(0, len(members), len(members))]) for _ in range(300)]
BOOT = {k: [ix[VALID[k][ix]] for ix in boots] for k in DELTA}
def goa(t, d): return (t * d).sum() / len(d) - t.mean() * d.mean()
rows = []
for pid, t in P.items():
    tf = t.astype(float)
    for k in DELTA:
        v = VALID[k]; tt = tf[v]; d = DELTA[k][v]; g = goa(tt, d)
        bs = [goa(tf[ix], DELTA[k][ix]) for ix in BOOT[k]]
        kk = int(tt.sum()); orc = np.sort(d)[::-1][:kk].sum() / len(d) - (kk / len(d)) * d.mean()
        rows.append({"policy_id": pid, "method": meta[pid][0], "budget_ref": meta[pid][1], "metric": k, "teacher_share": tt.mean(), "goa": g,
                     "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "standardized_goa": g / d.std(), "capture_of_oracle_excess": g / orc if orc > 1e-12 else np.nan})
M = pd.DataFrame(rows); M.to_csv(out / "policy_metric_gain.csv", index=False)

L = M[M.policy_id.isin(LEARNED)]
W = L.pivot(index="policy_id", columns="metric", values="goa"); Lo = L.pivot(index="policy_id", columns="metric", values="ci_lo")
say("\n== agreement across the 56 learned/RouteLLM policies (judge gain vs metric gain)")
rk = [{"metric": k, "spearman_policy_gain_vs_judge": W["judge"].corr(W[k], method="spearman"), "policies_ci_above_0": int((Lo[k] > 0).sum()), "judge_policies_ci_above_0": int((Lo["judge"] > 0).sum())} for k in MET]
RK = pd.DataFrame(rk); RK.to_csv(out / "rank_agreement.csv", index=False); say(RK.round(4).to_string(index=False))

near = pol.assign(d=(pol.budget_reference - 0.5).abs()).sort_values("d").groupby("method").head(1).policy_id.tolist()
sel = near + ["routellm_bert__0.50", "prompt_len_desc__0.50", "prompt_len_asc__0.50", "oracle_judge__0.50"]
def fmt(r): return f"{r.goa:.4f} [{r.ci_lo:.4f},{r.ci_hi:.4f}]"
T = M[M.policy_id.isin(sel)].copy(); T["txt"] = T.apply(fmt, axis=1)
TT = T.pivot(index="policy_id", columns="metric", values="txt")[["judge"] + list(MET)].loc[sel]
TT.insert(0, "teacher_share", [M[(M.policy_id == p) & (M.metric == "judge")].teacher_share.iloc[0] for p in sel])
say("\n== gain over random line near budget 0.5 (judge column = judge-based, others judge-free)"); say(TT.round(4).to_string())
cap = M[M.policy_id.isin(sel)].pivot(index="policy_id", columns="metric", values="capture_of_oracle_excess").loc[sel][["judge"] + list(MET)]
say("\n== capture of oracle excess at the same number of teacher calls"); say(cap.round(3).to_string())
json.dump({"experiment": "12E-judge-free-eval", "test_read": True, "purpose": "post-hoc judge-free evaluation of frozen policies", "policies_changed": False, "models_trained": 0,
           "bootstrap": 300, "seed_boot": 11, "metrics": {k: list(v) for k, v in MET.items()}, "baselines": ["prompt_len_desc", "prompt_len_asc", "oracle_judge"],
           "inputs": {k: [str(v), sha(v)] for k, v in {"frozen": FZ, "replay": RPL, "labels": LAB, "answer_features": AF, "generations": GEN, "routellm_scores": RL / "test_strong_win_rate.parquet", "routellm_thresholds": RL / "thresholds.json"}.items()},
           "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
(out / "SEND_BACK.txt").write_text("\n".join(log) + "\n"); say("\nRUN: " + str(out))
