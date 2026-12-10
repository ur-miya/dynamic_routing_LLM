import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd(); os.chdir(ROOT)
B = ROOT / "artifacts/benchmark_v3"
RL = ROOT / "artifacts/baselines/routellm/run_20261206T165534Z"
LATENCY = ROOT / "artifacts/baselines/routellm_latency/run_20261210T072801_356815Z/per_request.csv"
OLD = B / "cost_10b/run_20261203T154125_135609Z/table_measured.csv"
live = Path((B / "live_10a/latest_run.txt").read_text().strip())
r10 = Path((B / "live_10b_standin/latest_run.txt").read_text().strip())
m10 = json.loads((r10 / "manifest.json").read_text()); assert m10["status"] == "complete" and not m10.get("limit")
cost = sorted((B / "modeled_cost").glob("run_*"))[-1]
pre = json.loads(Path("artifacts/test_replay/frozen_v3/preflight_20261124T200030_635202Z/manifest.json").read_text())
el = pd.read_parquet(pre["eligible_output"]["path"]); ids = el["pair_id"].tolist(); cl = el.set_index("pair_id")["prompt_id"]

R = pd.DataFrame([json.loads(l) for l in (r10 / "results.jsonl").read_text().splitlines()]).drop_duplicates("pair_id", keep="last")
R = R[R.status == "ok"].set_index("pair_id").loc[ids]
tout = R.output_tokens.astype(float); tin = R.input_tokens.astype(float); lat = R.latency_ms.astype(float)
hist = pd.read_parquet("data/generations/test_generations.parquet", columns=["pair_id", "teacher_latency_ms", "teacher_output_tokens", "teacher_cache_hit"]).set_index("pair_id").loc[ids]
hu = hist[~hist.teacher_cache_hit.astype(bool) & (hist.teacher_output_tokens >= 50)]
rh = float((hu.teacher_latency_ms / hu.teacher_output_tokens).median())
a = float(R.request_ms[tout <= 20].median()) if (tout <= 20).sum() >= 10 else 500.0
r0 = float((R.request_ms / tout)[tout >= 50].median())
scen = {"measured": lat.to_numpy(), "rate_standin_median": (a + r0 * tout).to_numpy(), "rate_20": (a + 20 * tout).to_numpy(),
        "rate_32B_hist": (a + rh * tout).to_numpy(), "rate_smoke_loaded": (a + 52.2 * tout).to_numpy()}
tms = pd.DataFrame(scen, index=ids)

pol = pd.read_parquet(live / "policy_runs.parquet"); req = pd.read_parquet(live / "requests.parquet").set_index("pair_id").loc[ids]
Sd = pol.pivot(index="pair_id", columns="policy_id", values="student_side_ms").loc[ids]
F = pol.pivot(index="pair_id", columns="policy_id", values="teacher").loc[ids].astype(float)
Sd["always_student"] = req["generation_ms"].to_numpy(); F["always_student"] = 0.0
Sd["always_teacher"] = 0.0; F["always_teacher"] = 1.0
gen = req["generation_ms"].to_numpy(float); be = (req.base_ms + req.embedding_ms).to_numpy(float)
checks = []
for pid in ["direct_LR_BE__0.50", "direct_Ridge_BE__0.50"]:
    res = Sd[pid].to_numpy() - (1 - F[pid].to_numpy()) * gen - be
    checks.append(f"  {pid}: student_side_ms - ((1-F)*generation + base + embedding): mean={res.mean():.3f} ms, max|.|={np.abs(res).max():.3f} ms")

sc = pd.read_parquet(RL / "test_strong_win_rate.parquet").set_index("pair_id").loc[ids, "strong_win_rate"].to_numpy()
th = json.loads((RL / "thresholds.json").read_text())["thresholds_from_val"]
curve = pd.read_csv(RL / "routellm_test_curve.csv").set_index("policy_id")
lab = pd.read_parquet("data/labeled/weak_v1/test_labeled.parquet", columns=["pair_id", "q_T", "q_S"]).set_index("pair_id").loc[ids]
qT = lab.q_T.to_numpy(float); qS = lab.q_S.to_numpy(float)
pl = pd.read_csv(LATENCY)
rl_ms = {t: pl[pl.threads == t].groupby("pair_id").total_ms.mean().loc[ids].to_numpy() for t in (4, 16)}
newS, newF, Qrl, names = {}, {}, {}, []
for b, thr in th.items():
    name = f"routellm_bert__{float(b):.2f}"; f = (sc >= thr).astype(float); qq = float(np.where(f > 0, qT, qS).mean())
    if abs(f.mean() - curve.loc[name, "teacher_fraction"]) > 1e-9 or abs(qq - curve.loc[name, "row_quality"]) > 1e-9:
        raise SystemExit(f"RouteLLM decision rule mismatch for {name}: share {f.mean()} vs {curve.loc[name, 'teacher_fraction']}, quality {qq} vs {curve.loc[name, 'row_quality']}")
    newF[name] = f; newS[name] = rl_ms[4] + (1 - f) * gen; Qrl[name] = qq; names.append(name)
Sd = pd.concat([Sd, pd.DataFrame(newS, index=ids)], axis=1); F = pd.concat([F, pd.DataFrame(newF, index=ids)], axis=1)
tot = lambda s: Sd + F.mul(tms[s], axis=0)
Q = pd.concat([pd.read_csv(cost / "modeled_cost.csv").set_index("policy_id")["replay_quality"], pd.Series(Qrl)])

Tm = tot("measured"); cols = list(Tm.columns); iat = cols.index("always_teacher")
codes, _ = pd.factorize(cl.loc[ids].to_numpy()); K = codes.max() + 1
A = np.vstack([np.bincount(codes, weights=Tm[c].to_numpy(), minlength=K) for c in cols]).T
n = np.bincount(codes, minlength=K).astype(float)
rng = np.random.default_rng(42)
Cd = np.vstack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(1000)]).astype(float)
bs = (Cd @ A) / (Cd @ n)[:, None]
S_ = Sd.mean(); fl = F.mean(); Bp = F.mul(tout, axis=0).mean(); Cc = float(tout.mean())
rows = []
for i, c in enumerate(cols):
    den = Cc - Bp[c]; d = bs[:, i] - bs[:, iat]
    rows.append({"policy_id": c, "replay_quality": Q.get(c), "share_live": fl[c], "mean_total_s": Tm[c].mean() / 1000,
                 "ci_lo": np.quantile(bs[:, i], .025) / 1000, "ci_hi": np.quantile(bs[:, i], .975) / 1000,
                 "p95_total_s": Tm[c].quantile(.95) / 1000, "diff_vs_AT_s": (Tm[c].mean() - Tm["always_teacher"].mean()) / 1000,
                 "d_lo": np.quantile(d, .025) / 1000, "d_hi": np.quantile(d, .975) / 1000,
                 "teacher_tok_per_req": float(F[c].mul(tin + tout).mean()),
                 "break_even_ms_per_tok": (S_[c] + fl[c] * a - a) / den if den > 1e-9 else np.nan})
T1 = pd.DataFrame(rows)
T1["family"] = T1.policy_id.str.replace(r"__.*", "", regex=True); T1["budget"] = T1.policy_id.str.extract(r"__([\d.]+)")[0].astype(float)
T1 = T1.sort_values(["family", "budget"])
T2 = pd.DataFrame({s: tot(s).mean() / 1000 for s in scen}); T2.index.name = "policy_id"; T2 = T2.loc[T1.policy_id]
sens = []
for name in names:
    f = F[name].to_numpy(); base = (1 - f) * gen + f * tms["measured"].to_numpy()
    sens.append({"policy_id": name, "teacher_share": f.mean(), "router_ms_4thr": rl_ms[4].mean(), "router_ms_16thr": rl_ms[16].mean(),
                 "mean_total_s_no_router": base.mean() / 1000, "mean_total_s_4thr": (base + rl_ms[4]).mean() / 1000, "mean_total_s_16thr": (base + rl_ms[16]).mean() / 1000})
T3 = pd.DataFrame(sens); T3["overhead_share_4thr"] = T3.mean_total_s_4thr / T3.mean_total_s_no_router - 1
old = pd.read_csv(OLD).set_index("policy_id"); new = T1.set_index("policy_id"); common = old.index.intersection(new.index)
cmpc = ["mean_total_s", "ci_lo", "ci_hi", "p95_total_s", "diff_vs_AT_s"]
dd = (old.loc[common, cmpc] - new.loc[common, cmpc]).abs().max()

out = B / "cost_10b_routellm" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ"); out.mkdir(parents=True)
T1.to_csv(out / "table_measured_with_routellm.csv", index=False); T2.to_csv(out / "table_scenarios_with_routellm.csv"); T3.to_csv(out / "routellm_overhead_sensitivity.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for k, (s, ttl) in enumerate([("measured", "measured stand-in time"), ("rate_32B_hist", "teacher at historical 32B speed")]):
    mean_s = tot(s).mean() / 1000
    for f_, d_ in T1.groupby("family"):
        ax[k].plot(mean_s[d_.policy_id], d_.replay_quality, marker="o", label=f_)
    ax[k].set_title(ttl); ax[k].set_xlabel("mean total latency, s"); ax[k].grid(alpha=.3)
ax[0].set_ylabel("replay quality (historical answers)"); ax[0].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(out / "quality_vs_latency_with_routellm.png", dpi=140)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
json.dump({"experiment": "12D-cost", "status": "complete", "live_10a": str(live), "standin_run": str(r10), "routellm_run": str(RL), "latency_run": str(LATENCY.parent),
           "routellm_router_ms_basis": "mean of two passes per request, 4 CPU threads (primary); 16 threads sensitivity", "decision_rule": "teacher if strong_win_rate >= val threshold",
           "teacher_time_modeled": False, "winner_selected": False, "per_request_latency_sha256": sha(LATENCY), "scores_sha256": sha(RL / "test_strong_win_rate.parquet"),
           "thresholds_sha256": sha(RL / "thresholds.json"), "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
pr = lambda d: d.round(3).to_string(index=False)
txt = (f"RUN: {out}\nSTANDIN_RATES ms/token: measured_median={r0:.1f} historical_32B={rh:.1f} overhead_a={a/1000:.2f}s\n"
       "STUDENT-SIDE FORMULA CHECK:\n" + "\n".join(checks) + "\n"
       "REPRODUCTION vs earlier table (max abs diff over common policies):\n" + dd.to_string() + "\n\n"
       "TABLE 1: measured stand-in time (replay quality), incl. RouteLLM\n" + pr(T1[["policy_id", "replay_quality", "share_live", "mean_total_s", "ci_lo", "ci_hi", "p95_total_s", "diff_vs_AT_s", "d_lo", "d_hi", "teacher_tok_per_req", "break_even_ms_per_tok"]]) +
       "\n\nTABLE 2: mean total latency (s) by teacher speed scenario\n" + T2.round(2).reset_index().to_string(index=False) +
       "\n\nTABLE 3: RouteLLM router overhead sensitivity (measured scenario)\n" + T3.round(4).to_string(index=False) + "\n")
(out / "SEND_BACK.txt").write_text(txt); print(txt)
