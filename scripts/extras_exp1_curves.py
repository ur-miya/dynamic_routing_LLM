import copy, hashlib, json, os, sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.generation.runtime_policy_v3 import route_one
from rescore_trainval_v3 import aggregate_features

FREEZE = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
FREEZE_SHA = "c73580e80d7896f6fb5bc2bb59809b5274e6ae028f3a4cfdf20c94e9c0979380"
T = ROOT / "artifacts/test_replay/frozen_v3"
PRE = T / "preflight_20261124T200030_635202Z/manifest.json"
SCORING = T / "scoring_20261124T200951_383779Z/manifest.json"
ADD = ROOT / "artifacts/extras_v1/ADDENDUM.md"
REASONS = ["finish_error", "empty_answer", "finish_length", "confidence_missing"]
DIRECT = ["direct_LR_BE", "direct_LR_BEU", "direct_Ridge_BE", "direct_Ridge_BEU"]
FAM = DIRECT + ["cascade_A", "cascade_B", "hybrid_A", "hybrid_B"]
trap = getattr(np, "trapezoid", None) or np.trapz
G = np.linspace(0, 1, 1001); S10 = np.linspace(0.1, 1.0, 10)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hull(x, y):
    o = np.lexsort((-y, x)); x, y = x[o], y[o]
    k = np.r_[True, np.diff(x) > 0]; x, y = x[k], y[k]
    h = []
    for p in zip(x, y):
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= 0:
            h.pop()
        h.append(p)
    return np.array([a for a, _ in h]), np.maximum.accumulate(np.array([b for _, b in h]))


def metrics(x, y, qs, qt):
    hx, hy = hull(np.asarray(x, float), np.asarray(y, float)); gap = qt - qs
    qg = np.interp(G, hx, hy); q10 = np.interp(S10, hx, hy)

    def cpt(p):
        i = np.nonzero(qg >= qs + p * gap)[0]
        return float(G[i[0]]) if len(i) else np.nan
    return {"APGR": float(np.mean((q10 - qs) / gap)), "CPT50": cpt(.5), "CPT80": cpt(.8), "AIQ": float(trap(qg, G))}


assert ADD.exists(), "write ADDENDUM first"; assert sha(FREEZE) == FREEZE_SHA
fz = json.loads(FREEZE.read_text()); records = fz["policies"]; pt = fz["routing_protocol"]["prethreshold"]
pre = json.loads(PRE.read_text()); sc = json.loads(SCORING.read_text())
replay = Path((T / "latest_replay.txt").read_text().strip())
scores = pd.read_parquet(replay / "test_scores.parquet"); dec = pd.read_parquet(replay / "test_decisions.parquet")
summ = pd.read_csv(replay / "policy_summary.csv")
elig = pd.read_parquet(pre["eligible_output"]["path"]); ids = elig["pair_id"].tolist(); N = len(ids)
assert scores["pair_id"].tolist() == ids
qT = elig["q_T"].to_numpy(float); qS = elig["q_S"].to_numpy(float); delta = qT - qS
scored = pd.read_parquet(sc["outputs"]["test"]["path"]); assert scored["pair_id"].tolist() == ids
gen = pd.read_parquet("data/generations/test_generations.parquet", columns=["pair_id", "SGO", "student_output_tokens",
      "student_finish_reason", "student_status"]).set_index("pair_id").loc[ids].reset_index()
flags = []
for j in range(N):
    g = gen.iloc[j]
    post = aggregate_features(scored.iloc[j]["score_logprobs"], g["SGO"], int(g["student_output_tokens"]),
                              g["student_finish_reason"], g["student_status"])
    flags.append({k: float(post[k]) for k in REASONS})
dscore = {m: scores[m].to_numpy(float) for m in DIRECT}; gate = scores["gate"].to_numpy(float); prescore = dscore["direct_LR_BE"]


def run(r, m):
    direct = m.startswith("direct_"); out = np.empty(N, bool)
    for j in range(N):
        d = route_one(r, direct_score=float(dscore[m][j]) if direct else None,
                      pre_score=float(prescore[j]) if m.startswith("hybrid_") else None,
                      gate_score=float(gate[j]) if not direct else None, flags=flags[j],
                      prethreshold=r.get("prethreshold", pt))
        out[j] = bool(d["teacher"])
    return out


dm = {pid: g.set_index("pair_id")["teacher"].reindex(ids).to_numpy(bool) for pid, g in dec.groupby("policy_id")}
for r in records:
    assert (run(r, r["method"]) == dm[r["policy_id"]]).all(), "frozen decisions not reproduced: " + r["policy_id"]
print("SELF-CHECK: frozen decisions reproduced for", len(records), "policies", flush=True)

grid = lambda s: np.unique(np.concatenate([[-1e300], np.quantile(s, np.linspace(0, 1, 101)), [1e300]]))
Fm, TH, extra = {}, {}, {"oracle_delta": delta}
try:
    bt = pd.read_parquet("data/features/prompt/base_test.parquet", columns=["pair_id", "prompt_token_count"]).set_index("pair_id").loc[ids]
    extra["prompt_length"] = bt["prompt_token_count"].to_numpy(float)
except Exception as e:
    print("prompt_length heuristic skipped:", type(e).__name__)
for m in FAM:
    s = dscore[m] if m.startswith("direct_") else gate; TH[m] = grid(s)
    if m.startswith("direct_"):
        Fm[m] = s[:, None] >= TH[m][None, :]
    else:
        tpl = copy.deepcopy(next(r for r in records if r["method"] == m and r["threshold_policy"]["threshold"] is not None))
        tpl["threshold_policy"]["optional_disabled"] = False; cols = []
        for t in TH[m]:
            tpl["threshold_policy"]["threshold"] = float(t); cols.append(run(tpl, m))
        Fm[m] = np.column_stack(cols)
    sh = Fm[m].mean(0)
    assert abs(sh[0] - 1.0) < 1e-12 and np.all(np.diff(sh) <= 1e-12), f"sweep not monotone for {m}; send runtime_policy_v3.py"
for name, s in extra.items():
    TH[name] = np.unique(np.concatenate([[-1e300], s, [1e300]])) if name == "oracle_delta" else grid(s)
    Fm[name] = s[:, None] >= TH[name][None, :]
ALL = FAM + list(extra)

codes, _ = pd.factorize(elig["prompt_id"].to_numpy()); K = codes.max() + 1
n = np.bincount(codes, minlength=K).astype(float)
sS = np.bincount(codes, weights=qS, minlength=K); sT = np.bincount(codes, weights=qT, minlength=K)
rng = np.random.default_rng(42); B = 1000
Cd = np.vstack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(B)]).astype(float)
den = Cd @ n; qS_d = (Cd @ sS) / den; qT_d = (Cd @ sT) / den
M = {}
for name in ALL:
    F = Fm[name].astype(float)
    Fs = np.zeros((K, F.shape[1])); Ds = np.zeros_like(Fs)
    np.add.at(Fs, codes, F); np.add.at(Ds, codes, F * delta[:, None])
    shf = F.mean(0); qlf = qS.mean() + (F * delta[:, None]).mean(0)
    p0 = metrics(np.r_[0, 1, shf], np.r_[qS.mean(), qT.mean(), qlf], qS.mean(), qT.mean())
    shd = (Cd @ Fs) / den[:, None]; qd = ((Cd @ sS)[:, None] + Cd @ Ds) / den[:, None]
    dr = pd.DataFrame([metrics(np.r_[0, 1, shd[b]], np.r_[qS_d[b], qT_d[b], qd[b]], qS_d[b], qT_d[b]) for b in range(B)])
    M[name] = (p0, dr, shf, qlf)
    print("done", name, flush=True)

rows = []
for name in ALL:
    p0, dr, _, _ = M[name]; r_ = {"family": name}
    for k in ("APGR", "CPT50", "CPT80", "AIQ"):
        r_[k] = p0[k]; r_[k + "_lo"] = np.nanquantile(dr[k], .025); r_[k + "_hi"] = np.nanquantile(dr[k], .975)
    ratio = dr["APGR"] / M["oracle_delta"][1]["APGR"]
    r_["APGR/oracle"] = p0["APGR"] / M["oracle_delta"][0]["APGR"]; r_["APGR/oracle_lo"] = ratio.quantile(.025); r_["APGR/oracle_hi"] = ratio.quantile(.975)
    rows.append(r_)
rnd = metrics(np.r_[0, 1], np.r_[qS.mean(), qT.mean()], qS.mean(), qT.mean())
rows.append({"family": "random", **rnd})
MT = pd.DataFrame(rows)
pw = []
for a, b in combinations(FAM, 2):
    d = M[a][1]["APGR"] - M[b][1]["APGR"]; lo, hi = d.quantile(.025), d.quantile(.975)
    pw.append({"a": a, "b": b, "APGR_diff": M[a][0]["APGR"] - M[b][0]["APGR"], "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)})
PW = pd.DataFrame(pw).sort_values("APGR_diff", key=abs, ascending=False)

cand = {**dscore, "gate": gate, **({"prompt_length": extra["prompt_length"]} if "prompt_length" in extra else {})}
dg = []
for name, s in cand.items():
    r_ = {"score": name, "spearman_vs_delta": spearmanr(s, delta).correlation, "auc_delta_gt0": roc_auc_score(delta > 0, s),
          "auc_delta_ge_0.5": roc_auc_score(delta >= 0.5, s)}
    if "Ridge" in name or name == "gate":
        r_["R2"] = 1 - ((delta - s) ** 2).sum() / ((delta - delta.mean()) ** 2).sum(); r_["MAE"] = np.abs(delta - s).mean()
    dg.append(r_)
DG = pd.DataFrame(dg)
st = summ[summ.method.str.startswith(("cascade_", "hybrid_"))].copy()
sc_cols = [c for c in ["stage_direct", "stage_student_accepted", "stage_post_mandatory", "stage_post_gate", "stage_pre_teacher"] if c in st]
for c in sc_cols:
    st[c] = st[c].fillna(0) / st["rows"]
ST = st[["policy_id", "teacher_fraction", *sc_cols]]
floors = {m: float(Fm[m][:, -1].mean()) for m in FAM if not m.startswith("direct_")}

ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
out = ROOT / "artifacts/extras_v1/exp1_curves" / f"run_{ts}"; out.mkdir(parents=True)
pd.concat([pd.DataFrame({"family": nm, "threshold": TH[nm], "share": M[nm][2], "quality": M[nm][3]}) for nm in ALL]).to_csv(out / "curve_points.csv", index=False)
MT.to_csv(out / "metrics.csv", index=False); PW.to_csv(out / "pairwise_apgr.csv", index=False)
DG.to_csv(out / "diagnostics.csv", index=False); ST.to_csv(out / "stage_decomposition.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 6))
for name in ALL:
    hx, hy = hull(np.r_[0, 1, M[name][2]], np.r_[qS.mean(), qT.mean(), M[name][3]])
    ax.plot(hx, hy, label=name, ls=":" if name in extra else "-")
ax.plot([0, 1], [qS.mean(), qT.mean()], "k--", label="random")
ax.set_xlabel("teacher share"); ax.set_ylabel("row quality (replay)"); ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(out / "curves.png", dpi=140)
json.dump({"status": "complete", "addendum_sha256": sha(ADD), "freeze_sha256": FREEZE_SHA, "replay": str(replay),
           "script_sha256": sha(Path(__file__)), "bootstrap": {"B": B, "seed": 42, "cluster": "prompt_id"},
           "apgr_grid": S10.tolist(), "curve_type": "upper concave hull incl. endpoints always_student/always_teacher",
           "thresholds_changed_for_frozen_policies": False, "selection_using_test": False, "api_called": False,
           "inputs_sha256": {n_: sha(replay / n_) for n_ in ("test_scores.parquet", "test_decisions.parquet", "policy_summary.csv")}},
          open(out / "manifest.json", "w"), indent=2)
f3 = lambda d: d.round(3).to_string(index=False)
txt = (f"RUN: {out}\nSELF-CHECK: frozen decisions reproduced for {len(records)} policies\n"
       f"ENDPOINTS: always_student={qS.mean():.3f} always_teacher={qT.mean():.3f}\n"
       f"FLOOR SHARE (gate=+inf): {json.dumps({k: round(v, 3) for k, v in floors.items()})}\n\n"
       "METRICS (hull curve on teacher share; CI = cluster bootstrap)\n" + f3(MT) + "\n\n"
       "PAIRWISE APGR DIFFERENCES\n" + f3(PW) + "\n\nDIAGNOSTICS\n" + f3(DG) + "\n\nSTAGE DECOMPOSITION (fractions of rows)\n" + f3(ST) + "\n")
(out / "SEND_BACK.txt").write_text(txt); print(txt)
