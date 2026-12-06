import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.cwd()
RUN = Path((ROOT / "artifacts/baselines/routellm/latest_run.txt").read_text().strip())
RP = ROOT / "artifacts/test_replay/frozen_v3/replay_20261126T175353_373510Z"
AN = ROOT / "artifacts/test_replay/frozen_v3/analysis_20261126T180628_293039Z"
B, SEED = 2000, 20261206

dec = pd.read_parquet(RP / "test_decisions.parquet")
ids = dec.pair_id.unique()
T = pd.read_parquet("data/labeled/weak_v1/test_labeled.parquet", columns=["pair_id", "prompt_id", "q_S", "q_T"])
T = T[T.pair_id.isin(ids)].merge(pd.read_parquet(RUN / "test_strong_win_rate.parquet"), on="pair_id", how="left")
assert len(T) == 1975 and T.strong_win_rate.notna().all()
V = pd.read_parquet("data/labeled/weak_v1/val_labeled.parquet", columns=["pair_id", "train_eligible", "quality_valid"])
V = V[V.train_eligible.fillna(False).astype(bool) & V.quality_valid.fillna(False).astype(bool)]
V = V.merge(pd.read_parquet(RUN / "val_strong_win_rate.parquet"), on="pair_id", how="left")
assert len(V) == 1847 and V.strong_win_rate.notna().all(), len(V)

mS, mT = T.q_S.mean(), T.q_T.mean()

def metrics(teacher):
    ch = np.where(teacher, T.q_T.to_numpy(), T.q_S.to_numpy())
    eq = pd.Series(ch).groupby(T.prompt_id.to_numpy()).mean().mean()
    f = teacher.mean()
    return ch.mean(), eq, f, ch.mean() - (mS + f * (mT - mS))

def boot(teacher):
    ch = np.where(teacher, T.q_T.to_numpy(), T.q_S.to_numpy())
    a = pd.DataFrame({"p": T.prompt_id.to_numpy(), "n": 1.0, "s": T.q_S.to_numpy(), "t": T.q_T.to_numpy(),
                      "c": ch, "k": teacher.astype(float)}).groupby("p").sum()
    idx = np.random.default_rng(SEED).integers(0, len(a), (B, len(a)))
    n, s, t, c, k = (a[x].to_numpy()[idx].sum(1) for x in ["n", "s", "t", "c", "k"])
    g = c / n - (s / n + (k / n) * (t / n - s / n))
    return np.percentile(g, 2.5), np.percentile(g, 97.5)

pid = "direct_LR_BE__0.10"
tt = dec[dec.policy_id == pid].set_index("pair_id").teacher.reindex(T.pair_id).to_numpy().astype(bool)
r = metrics(tt)
ps = pd.read_csv(RP / "policy_summary.csv").set_index("policy_id").loc[pid]
gl = pd.read_csv(AN / "gain_over_line.csv")
gl = gl[gl.cluster == "prompt_id"].set_index("policy_id")
print("repro", pid, [round(x, 4) for x in r], "| expected", round(ps.row_quality, 4), round(ps.equal_prompt_quality, 4),
      round(ps.teacher_fraction, 4), round(gl.loc[pid, "gain_over_line"], 4))
assert abs(r[0] - ps.row_quality) < 1e-6 and abs(r[1] - ps.equal_prompt_quality) < 1e-6 and abs(r[3] - gl.loc[pid, "gain_over_line"]) < 1e-6

rows, thr = [], {}
for f in np.round(np.arange(0.05, 0.951, 0.05), 2):
    th = float(np.quantile(V.strong_win_rate, 1 - f)); thr[str(f)] = th
    teacher = (T.strong_win_rate.to_numpy() >= th)
    rq, eq, tf, g = metrics(teacher); lo, hi = boot(teacher)
    rows.append({"policy_id": f"routellm_bert__{f:.2f}", "source": "routellm_val_calibrated", "budget": f, "val_threshold": th,
                 "teacher_fraction": tf, "row_quality": rq, "equal_prompt_quality": eq, "gain_over_line": g,
                 "ci95_lo": lo, "ci95_hi": hi})
R = pd.DataFrame(rows)
ours = pd.read_csv(RP / "policy_summary.csv")[["policy_id", "teacher_fraction", "row_quality", "equal_prompt_quality"]]
ours = ours.merge(gl[["gain_over_line", "ci95_lo", "ci95_hi"]], left_on="policy_id", right_index=True, how="left")
ours["source"] = "ours_frozen_v3"
out = pd.concat([ours, R], ignore_index=True)
R.to_csv(RUN / "routellm_test_curve.csv", index=False)
out.to_csv(RUN / "combined_baseline_table.csv", index=False)
json.dump({"val_rows": len(V), "test_rows": len(T), "bootstrap": B, "seed": SEED, "thresholds_from_val": thr},
          open(RUN / "thresholds.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(R[R.budget.isin([0.1, 0.2, 0.3, 0.5, 0.8])][["policy_id", "teacher_fraction", "row_quality", "gain_over_line", "ci95_lo", "ci95_hi"]].round(4).to_string(index=False))
print("saved", RUN)
