import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.cwd()
RUN = Path((ROOT / "artifacts/baselines/routellm/latest_run.txt").read_text().strip())
RP = ROOT / "artifacts/test_replay/frozen_v3/replay_20261126T175353_373510Z"
B, SEED = 2000, 20261206
dec = pd.read_parquet(RP / "test_decisions.parquet")
T = pd.read_parquet("data/labeled/weak_v1/test_labeled.parquet", columns=["pair_id", "prompt_id", "q_S", "q_T"])
T = T[T.pair_id.isin(dec.pair_id.unique())].merge(pd.read_parquet(RUN / "test_strong_win_rate.parquet"), on="pair_id")
assert len(T) == 1975
thr = {float(k): v for k, v in json.load(open(RUN / "thresholds.json"))["thresholds_from_val"].items()}
qS, qT = T.q_S.to_numpy(), T.q_T.to_numpy()
mS, mT = qS.mean(), qT.mean()
up, inv = np.unique(T.prompt_id.to_numpy(), return_inverse=True)
agg = lambda x: np.bincount(inv, weights=x, minlength=len(up))
n, s, t = agg(np.ones(len(T))), agg(qS), agg(qT)
idx = np.random.default_rng(SEED).integers(0, len(up), (B, len(up)))
N, S, TT = n[idx].sum(1), s[idx].sum(1), t[idx].sum(1)

def gains(tea):
    c, k = agg(np.where(tea, qT, qS)), agg(tea.astype(float))
    C, K = c[idx].sum(1), k[idx].sum(1)
    return C / N - (S / N + (K / N) * (TT / N - S / N))

def gain_full(tea):
    return np.where(tea, qT, qS).mean() - (mS + tea.mean() * (mT - mS))

summ = pd.read_csv(RP / "policy_summary.csv")
print(summ.role.value_counts().to_dict())
summ = summ[~summ.policy_id.str.startswith("always_")]
rows, alpha = [], 0.05 / len(summ)
for _, r in summ.iterrows():
    pid, b = r.policy_id, float(r.budget_reference)
    tp = dec[dec.policy_id == pid].set_index("pair_id").teacher.reindex(T.pair_id).to_numpy().astype(bool)
    tr = T.strong_win_rate.to_numpy() >= thr[b]
    d = gains(tp) - gains(tr)
    rows.append({"policy_id": pid, "budget": b, "ours_teacher_fraction": tp.mean(), "routellm_teacher_fraction": tr.mean(),
                 "gain_ours": gain_full(tp), "gain_routellm": gain_full(tr), "diff": gain_full(tp) - gain_full(tr),
                 "ci95_lo": np.percentile(d, 2.5), "ci95_hi": np.percentile(d, 97.5),
                 "ci_bonf_lo": np.percentile(d, 100 * alpha / 2), "ci_bonf_hi": np.percentile(d, 100 * (1 - alpha / 2))})
D = pd.DataFrame(rows).sort_values("diff", ascending=False)
D["sig_95"] = D.ci95_lo > 0
D["sig_bonf"] = D.ci_bonf_lo > 0
D.to_csv(RUN / "paired_vs_routellm.csv", index=False)
pd.set_option("display.width", 220)
print(D[["policy_id", "ours_teacher_fraction", "routellm_teacher_fraction", "diff", "ci95_lo", "ci95_hi", "sig_95", "sig_bonf"]].round(4).to_string(index=False))
print("sig_95:", int(D.sig_95.sum()), "| sig_bonf:", int(D.sig_bonf.sum()), "| of", len(D), "| ours worse (diff<0):", int((D["diff"] < 0).sum()))
