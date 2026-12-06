import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
B = ROOT / "artifacts/benchmark_v3"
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
tot = lambda s: Sd + F.mul(tms[s], axis=0)
Q = pd.read_csv(cost / "modeled_cost.csv").set_index("policy_id")["replay_quality"]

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
    den = Cc - Bp[c]
    d = bs[:, i] - bs[:, iat]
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

L = pd.DataFrame([json.loads(l) for l in (r10 / "load.jsonl").read_text().splitlines()])
strata = []
if "running" in L:
    R2 = R.copy(); R2["start_t"] = R2.finished_utc.map(lambda s: pd.Timestamp(s).timestamp()) - R2.request_ms / 1000
    R2["ms_tok"] = R2.request_ms / R2.output_tokens
    M = pd.merge_asof(R2.sort_values("start_t"), L.dropna(subset=["running"]).sort_values("t")[["t", "running"]],
                      left_on="start_t", right_on="t", direction="nearest")
    M["bucket"] = pd.cut(M.running, [-1, 2, 4, 1e9], labels=["running<=2", "running=3-4", "running>=5"])
    for b, g in M.groupby("bucket", observed=True):
        gg = g[g.output_tokens >= 50]
        strata.append(f"  {b}: n={len(g)} median_request_s={g.request_ms.median()/1000:.2f} median_ms_per_tok={gg.ms_tok.median():.1f}")

ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
out = B / "cost_10b" / f"run_{ts}"; out.mkdir(parents=True)
T1.to_csv(out / "table_measured.csv", index=False); T2.to_csv(out / "table_scenarios.csv")
fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for k, (s, ttl) in enumerate([("measured", "measured stand-in time"), ("rate_32B_hist", "teacher at historical 32B speed")]):
    mean_s = tot(s).mean() / 1000
    for f, d in T1.groupby("family"):
        ax[k].plot(mean_s[d.policy_id], d.replay_quality, marker="o", label=f)
    ax[k].set_title(ttl); ax[k].set_xlabel("mean total latency, s"); ax[k].grid(alpha=.3)
ax[0].set_ylabel("replay quality (historical answers)"); ax[0].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(out / "quality_vs_latency.png", dpi=140)
json.dump({"status": "complete", "live_10a": str(live), "standin_run": str(r10), "latency_basis": "measured stand-in (latency_ms incl retries) + scenarios",
           "teacher_time_modeled": False, "quality_source": "replay (historical 32B labels)", "winner_selected": False,
           "results_sha256": hashlib.sha256((r10 / "results.jsonl").read_bytes()).hexdigest()}, open(out / "manifest.json", "w"), indent=2)

pr = lambda d: d.round(3).to_string(index=False)
txt = (f"RUN: {out}\nSTANDIN_RATES ms/token: measured_median={r0:.1f} historical_32B={rh:.1f}  overhead_a={a/1000:.2f}s\n"
       f"LOAD STRATA (server-wide running requests at request start):\n" + ("\n".join(strata) if strata else "  no load data") + "\n\n"
       "TABLE 1: measured stand-in time (replay quality)\n" + pr(T1[["policy_id", "replay_quality", "share_live", "mean_total_s", "ci_lo", "ci_hi",
        "p95_total_s", "diff_vs_AT_s", "d_lo", "d_hi", "teacher_tok_per_req", "break_even_ms_per_tok"]]) +
       "\n\nTABLE 2: mean total latency (s) by teacher speed scenario\n" + T2.round(2).reset_index().to_string(index=False) + "\n")
(out / "SEND_BACK.txt").write_text(txt); print(txt)
