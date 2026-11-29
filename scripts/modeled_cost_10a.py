import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
T = ROOT / "artifacts/test_replay/frozen_v3"; B = ROOT / "artifacts/benchmark_v3"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


run = Path((B / "live_10a/latest_run.txt").read_text().strip())
m = json.loads((run / "manifest.json").read_text())
assert m["status"] == "complete" and not m.get("limit")
for n, h in m["outputs"].items():
    assert sha(run / n) == h, n
replay = Path((T / "latest_replay.txt").read_text().strip())
pre = json.loads((T / "preflight_20261124T200030_635202Z/manifest.json").read_text())
el = pd.read_parquet(pre["eligible_output"]["path"])
ids = el["pair_id"].tolist(); cl = el.set_index("pair_id")["prompt_id"]

h = pd.read_parquet("data/generations/test_generations.parquet", columns=[
    "pair_id", "teacher_latency_ms", "teacher_input_tokens", "teacher_output_tokens", "teacher_cache_hit"]).set_index("pair_id").loc[ids]
X = h[["teacher_input_tokens", "teacher_output_tokens"]].to_numpy(float)
unc = ~h["teacher_cache_hit"].to_numpy(bool); y = h["teacher_latency_ms"].to_numpy(float)
cv = cross_val_predict(LinearRegression(), X[unc], y[unc], cv=KFold(5, shuffle=True, random_state=42))
ss = ((y[unc] - cv) ** 2).sum() / ((y[unc] - y[unc].mean()) ** 2).sum()
mae = np.abs(y[unc] - cv).mean(); mape = np.median(np.abs(y[unc] - cv) / y[unc])
lr = LinearRegression().fit(X[unc], y[unc])
pred = np.maximum(lr.predict(X), 1000.0)
t_ms = pd.Series(np.where(unc, y, pred), index=ids)
sens = pred.mean()

req = pd.read_parquet(run / "requests.parquet").set_index("pair_id").loc[ids]
pol = pd.read_parquet(run / "policy_runs.parquet")
tok = pd.Series((h["teacher_input_tokens"] + h["teacher_output_tokens"]).to_numpy(), index=ids)
pol["total_ms"] = pol["student_side_ms"] + pol["teacher"] * pol["pair_id"].map(t_ms)
pol["teacher_tokens"] = pol["teacher"] * pol["pair_id"].map(tok)
wide = pol.pivot(index="pair_id", columns="policy_id", values="total_ms").loc[ids]
wide["always_student"] = req["generation_ms"].to_numpy(); wide["always_teacher"] = t_ms.to_numpy()

codes, _ = pd.factorize(cl.loc[ids].to_numpy()); K = codes.max() + 1
A = np.vstack([np.bincount(codes, weights=wide[c].to_numpy(), minlength=K) for c in wide.columns]).T
n = np.bincount(codes, minlength=K).astype(float)
rng = np.random.default_rng(42)
C = np.vstack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(1000)]).astype(float)
bs = (C @ A) / (C @ n)[:, None]
g = pol.groupby("policy_id")
qs = pd.read_csv(replay / "policy_summary.csv").set_index("policy_id")
rows = []
for i, c in enumerate(wide.columns):
    r = {"policy_id": c, "replay_quality": qs.loc[c, "row_quality"], "share_replay": qs.loc[c, "teacher_fraction"],
         "mean_total_s": wide[c].mean() / 1000, "ci_lo": np.quantile(bs[:, i], .025) / 1000,
         "ci_hi": np.quantile(bs[:, i], .975) / 1000, "p95_total_s": wide[c].quantile(.95) / 1000}
    if c in g.groups:
        s = g.get_group(c)
        r.update(share_live=s["teacher"].mean(), student_gen_frac=s["student_needed"].mean(),
                 teacher_tok_per_req=s["teacher_tokens"].mean())
    else:
        r.update(share_live=float(c == "always_teacher"), student_gen_frac=float(c == "always_student"),
                 teacher_tok_per_req=tok.mean() if c == "always_teacher" else 0.0)
    rows.append(r)
S = pd.DataFrame(rows)
S["family"] = S["policy_id"].str.replace(r"__.*", "", regex=True)
S["budget"] = S["policy_id"].str.extract(r"__([\d.]+)")[0].astype(float)
S = S.sort_values(["family", "budget"])

out = B / "modeled_cost" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
out.mkdir(parents=True)
S.to_csv(out / "modeled_cost.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 6))
for f, d in S.groupby("family"):
    ax.plot(d["mean_total_s"], d["replay_quality"], marker="o", label=f)
ax.set_xlabel("Mean total latency per request, s (teacher time MODELED)"); ax.set_ylabel("Replay quality (historical answers)")
ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(out / "quality_vs_latency.png", dpi=140)
json.dump({"status": "complete", "live_run": str(run), "teacher_time": "modeled: observed for uncached rows, linear token model for cached",
           "cv_r2": float(ss and 1 - ss), "cv_mae_ms": float(mae), "teacher_api_called": False, "winner_selected": False},
          open(out / "manifest.json", "w"), indent=2)
txt = (f"RUN: {out}\nTEACHER_TIME: MODELED (uncached observed, cached imputed by tokens)\n"
       f"TOKEN_MODEL_CV: R2={1-ss:.3f} MAE={mae/1000:.2f}s median_rel_err={mape:.3f} (n={unc.sum()})\n"
       f"MODEL_COEF: ms = {lr.intercept_:.0f} + {lr.coef_[0]:.2f}*in + {lr.coef_[1]:.2f}*out\n"
       f"MEAN_TEACHER_S: observed-else-predicted={t_ms.mean()/1000:.2f}, all-predicted={sens/1000:.2f}\n\n"
       + S[["policy_id", "replay_quality", "share_replay", "share_live", "mean_total_s", "ci_lo", "ci_hi", "p95_total_s",
            "student_gen_frac", "teacher_tok_per_req"]].round(3).to_string(index=False) + "\n")
(out / "SEND_BACK.txt").write_text(txt); print(txt)
