import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path.cwd()
FZ = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
RPL = ROOT / "artifacts/test_replay/frozen_v3/replay_20261126T175353_373510Z/test_decisions.parquet"
def lab_path(split): return ROOT / f"data/labeled/weak_v1/{split}_labeled.parquet"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
out = ROOT / "artifacts/analysis/12C" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
out.mkdir(parents=True, exist_ok=False); log = []
def say(s=""):
    print(s, flush=True); log.append(str(s))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40)

say("== finish reasons and truncation rates by split")
for split in ["train", "val", "test"]:
    df = pd.read_parquet(lab_path(split), columns=["train_eligible", "teacher_finish_reason", "student_finish_reason", "acceptable_T", "acceptable_S"])
    for name, d in [("all", df), ("eligible", df[df.train_eligible.astype(bool)])]:
        say(f"{split}/{name}: n={len(d)} teacher={d.teacher_finish_reason.value_counts(dropna=False).to_dict()} student={d.student_finish_reason.value_counts(dropna=False).to_dict()}")
    e = df[df.train_eligible.astype(bool)]
    say(f"{split}/eligible acceptable_T={e.acceptable_T.value_counts(dropna=False).to_dict()} acceptable_S={e.acceptable_S.value_counts(dropna=False).to_dict()}")

pol = pd.DataFrame(json.load(open(FZ))["policies"])[["policy_id", "method", "budget_reference"]]
lab_all = pd.read_parquet(lab_path("test"))
lab = lab_all[lab_all.train_eligible.astype(bool)].set_index("pair_id")
dec = pd.read_parquet(RPL).merge(pol, on="policy_id")
pairs = lab.index.to_numpy(); n = len(pairs)
assert n == 1975 and len(dec) == 37 * n
if "length" not in set(lab.teacher_finish_reason.astype(str)):
    raise SystemExit("no 'length' value in teacher_finish_reason; see counts above")
P = {pid: g.set_index("pair_id").loc[pairs].teacher.to_numpy(bool) for pid, g in dec.groupby("policy_id")}
qT = lab.q_T.to_numpy(float); qS = lab.q_S.to_numpy(float); D = qT - qS
TR = (lab.teacher_finish_reason.astype(str) == "length").to_numpy(); SR = (lab.student_finish_reason.astype(str) == "length").to_numpy()
qT2 = qT.copy(); qT2[TR] = np.maximum(qT[TR], qT[~TR].mean()); D2 = qT2 - qS
cl = pd.factorize(lab.prompt_id.astype(str))[0]; members = [np.flatnonzero(cl == c) for c in range(cl.max() + 1)]
brng = np.random.default_rng(11)
boots = [np.concatenate([members[c] for c in brng.integers(0, len(members), len(members))]) for _ in range(300)]

st = pd.DataFrame({"teacher_trunc": TR, "student_trunc": SR, "qS": qS, "qT": qT, "delta": D, "pos": D > 0, "label": lab.label.astype(str).to_numpy()})
say("\n== test strata (eligible)")
say(st.groupby(["teacher_trunc", "student_trunc"]).agg(n=("delta", "size"), mean_qS=("qS", "mean"), mean_qT=("qT", "mean"), mean_delta=("delta", "mean"), share_delta_gt0=("pos", "mean")).round(4).to_string())
say("teacher_trunc share by label:"); say(pd.crosstab(st.label, st.teacher_trunc, normalize="index").round(3).to_string())
say(f"teacher_trunc share={TR.mean():.4f}; student_trunc share={SR.mean():.4f}; mean q_T trunc={qT[TR].mean():.4f} vs not={qT[~TR].mean():.4f}")

def goa(t, Dv, m):
    tt = t[m]; d = Dv[m]
    return (tt * d).sum() / len(d) - tt.mean() * d.mean()
def goa_ci(t, Dv, m):
    bs = []
    for ix in boots:
        ixm = ix[m[ix]]; tt = t[ixm]; d = Dv[ixm]
        bs.append((tt * d).sum() / len(d) - tt.mean() * d.mean())
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
ALL = np.ones(n, bool); rows = []
for _, pr in pol.iterrows():
    t = P[pr.policy_id]; r = {"policy_id": pr.policy_id, "method": pr.method, "budget_ref": pr.budget_reference, "teacher_share": t.mean(),
                              "share_on_Ttrunc_rows": t[TR].mean(), "share_on_Tok_rows": t[~TR].mean(), "goa_ALL": goa(t, D, ALL), "goa_Tok": goa(t, D, ~TR),
                              "goa_Ttrunc": goa(t, D, TR), "goa_optimistic": goa(t, D2, ALL)}
    r["Tok_lo"], r["Tok_hi"] = goa_ci(t, D, ~TR); r["opt_lo"], r["opt_hi"] = goa_ci(t, D2, ALL)
    rows.append(r)
PM = pd.DataFrame(rows); PM.to_csv(out / "policy_truncation_sensitivity.csv", index=False)
st.groupby(["teacher_trunc", "student_trunc"]).size().rename("n").reset_index().to_csv(out / "strata.csv", index=False)
say("\n== gain over random by evaluation set (frozen decisions)")
say(PM.round(4).to_string(index=False))
say("\nSpearman over 37 policies: ALL vs Tok %.3f; ALL vs optimistic %.3f" % (spearmanr(PM.goa_ALL, PM.goa_Tok)[0], spearmanr(PM.goa_ALL, PM.goa_optimistic)[0]))
say("policies with CI above 0: ALL-based unknown here; Tok: %d/37; optimistic: %d/37" % ((PM.Tok_lo > 0).sum(), (PM.opt_lo > 0).sum()))
json.dump({"experiment": "12C", "test_read": True, "purpose": "post-hoc sensitivity of frozen policies to teacher truncation", "policies_changed": False, "models_trained": 0,
           "bootstrap": 300, "seed_boot": 11, "truncated_definition": "teacher_finish_reason == 'length'", "optimistic_scenario": "q_T of truncated rows raised to at least mean q_T of non-truncated rows (hypothetical)",
           "inputs": {k: [str(v), sha(v)] for k, v in {"frozen": FZ, "replay": RPL, "test_labeled": lab_path("test")}.items()}, "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
(out / "SEND_BACK.txt").write_text("\n".join(log) + "\n"); say("\nRUN: " + str(out))
