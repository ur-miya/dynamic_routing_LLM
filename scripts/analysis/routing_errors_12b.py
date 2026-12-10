import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.cwd()
FZ = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
RPL = ROOT / "artifacts/test_replay/frozen_v3/replay_20261126T175353_373510Z/test_decisions.parquet"
LIVE = ROOT / "artifacts/benchmark_v3/live_10a/run_20261129T084141_407030Z"
LAB = ROOT / "data/labeled/weak_v1/test_labeled.parquet"
TRAIN_SCORED = ROOT / "artifacts/scoring_v3/rescored_v1/run_20261115T123722_934796Z/scored_train.parquet"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

out = ROOT / "artifacts/analysis/12B" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
out.mkdir(parents=True, exist_ok=False)
log = []
def say(s=""):
    print(s, flush=True); log.append(str(s))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40)

pol = pd.DataFrame(json.load(open(FZ))["policies"])[["policy_id", "method", "budget_reference"]]
lab = pd.read_parquet(LAB)
lab = lab[lab.train_eligible.astype(bool)].set_index("pair_id")
dec = pd.read_parquet(RPL).merge(pol, on="policy_id")
pairs = lab.index.to_numpy(); n = len(pairs)
assert n == 1975 and dec.policy_id.nunique() == 37 and len(dec) == 37 * n and set(dec.pair_id) == set(pairs)
qT = lab.q_T.to_numpy(float); qS = lab.q_S.to_numpy(float); D = qT - qS
say(f"rows={n}; max|delta_col - (q_T-q_S)|={np.abs(lab.delta.to_numpy(float) - D).max():.3e}; mean_delta={D.mean():.4f}; share_delta_gt0={(D > 0).mean():.3f}")
crit = ((lab.acceptable_T == "yes") & (lab.acceptable_S == "no")).to_numpy()
say(f"critical cases (teacher acceptable, student not): {int(crit.sum())} ({crit.mean():.3f})")
cl = pd.factorize(lab.prompt_id.astype(str))[0]
members = [np.flatnonzero(cl == c) for c in range(cl.max() + 1)]
brng = np.random.default_rng(11)
boots = [np.concatenate([members[c] for c in brng.integers(0, len(members), len(members))]) for _ in range(300)]
cs = np.concatenate([[0.0], np.cumsum(np.sort(D)[::-1])])

P = {}
for pid, g in dec.groupby("policy_id"):
    g = g.set_index("pair_id").loc[pairs]
    P[pid] = {"t": g.teacher.to_numpy(bool), "sn": g.student_needed.to_numpy(bool), "st": g.stage.to_numpy(str)}

def goa(t, ix=None):
    d = D if ix is None else D[ix]; tt = t if ix is None else t[ix]
    return (tt * d).sum() / len(d) - tt.mean() * d.mean()

rows, stage_rows, seg_rows = [], [], []
segs = {"label": lab.label.astype(str).to_numpy(), "has_history": lab.has_history.astype(str).to_numpy()}
for _, pr in pol.iterrows():
    pid = pr.policy_id; t = P[pid]["t"]; st = P[pid]["st"]; k = int(t.sum())
    gain = (t * D).sum() / n; g_ = goa(t); bs = np.array([goa(t, ix) for ix in boots])
    oracle = cs[k] / n
    rows.append({"policy_id": pid, "method": pr.method, "budget_ref": pr.budget_reference, "teacher_share": t.mean(),
                 "gain_vs_student": gain, "gain_over_random": g_, "ci95_lo": np.percentile(bs, 2.5), "ci95_hi": np.percentile(bs, 97.5),
                 "share_of_oracle_gain": gain / oracle if oracle > 0 else np.nan,
                 "wasted_share_of_calls": (t & (D <= 0)).sum() / max(k, 1),
                 "critical_recall": (t & crit).sum() / crit.sum(), "critical_precision": (t & crit).sum() / max(k, 1),
                 "quality_row": np.where(t, qT, qS).mean()})
    for s in np.unique(st):
        m = st == s
        stage_rows.append({"policy_id": pid, "method": pr.method, "budget_ref": pr.budget_reference, "stage": s, "n": int(m.sum()), "row_share": m.mean(),
                           "mean_delta": D[m].mean(), "share_delta_gt0": (D[m] > 0).mean(), "share_critical": crit[m].mean(),
                           "mean_qS": qS[m].mean(), "mean_qT": qT[m].mean(), "sum_delta_over_N": D[m].sum() / n})
    for sname, sv in segs.items():
        for v in np.unique(sv):
            m = sv == v
            seg_rows.append({"policy_id": pid, "method": pr.method, "budget_ref": pr.budget_reference, "segment": sname, "value": v, "n": int(m.sum()),
                             "teacher_share": t[m].mean(), "mean_delta": D[m].mean(), "gain_vs_student": (t[m] * D[m]).sum() / m.sum(),
                             "gain_over_random": (t[m] * D[m]).sum() / m.sum() - t[m].mean() * D[m].mean(), "critical_recall": (t[m] & crit[m]).sum() / max(crit[m].sum(), 1)})
PM = pd.DataFrame(rows); SM = pd.DataFrame(stage_rows); GM = pd.DataFrame(seg_rows)
PM.to_csv(out / "policy_metrics.csv", index=False); SM.to_csv(out / "stage_metrics.csv", index=False); GM.to_csv(out / "segment_metrics.csv", index=False)
say("\n== policy metrics (test, frozen policies, actual teacher share)")
say(PM.round(4).to_string(index=False))
say("\n== stage metrics, hybrid and cascade")
say(SM[SM.method.str.startswith(("hybrid", "cascade"))].round(4).to_string(index=False))
near = pol.assign(d=(pol.budget_reference - 0.5).abs()).sort_values("d").groupby("method").head(1).policy_id.tolist()
say("\n== segments for the policy nearest to budget 0.5 per method")
say(GM[GM.policy_id.isin(near)].round(4).to_string(index=False))

q = pd.read_parquet(LIVE / "policy_runs.parquet"); rq = pd.read_parquet(LIVE / "requests.parquet")
chk = q.merge(dec[["policy_id", "pair_id", "teacher", "student_needed", "stage"]].rename(columns={"teacher": "t_rp", "student_needed": "sn_rp", "stage": "st_rp"}), on=["policy_id", "pair_id"])
assert len(chk) == len(q) == len(dec)
chk["changed"] = (chk.teacher != chk.t_rp) | (chk.student_needed != chk.sn_rp) | (chk.stage != chk.st_rp)
say("\n== live vs replay")
say(f"r_* equals replay file: teacher {(chk.r_teacher == chk.t_rp).mean():.6f}, student_needed {(chk.r_student == chk.sn_rp).mean():.6f}, stage {(chk.r_stage == chk.st_rp).mean():.6f}")
say(f"changed rows (live vs replay file): {int(chk.changed.sum())}; match==False rows: {int((~chk.match).sum())}; agreement of the two flags: {(chk.changed == ~chk.match).mean():.6f}")
chk = chk.merge(pol[["policy_id", "method"]], on="policy_id").merge(rq[["pair_id", "text_identical_to_historical", "ids_identical_to_historical"]].drop_duplicates("pair_id"), on="pair_id", how="left")
chk = chk.merge(pd.DataFrame({"pair_id": pairs, "qT": qT, "qS": qS}), on="pair_id")
chk["to_teacher"] = chk.teacher & ~chk.t_rp; chk["to_student"] = ~chk.teacher & chk.t_rp
chk["q_live"] = np.where(chk.teacher, chk.qT, chk.qS); chk["q_replay"] = np.where(chk.t_rp, chk.qT, chk.qS)
LV = chk.groupby(["method", "policy_id"]).agg(changed=("changed", "sum"), to_teacher=("to_teacher", "sum"), to_student=("to_student", "sum"),
                                              share_live=("teacher", "mean"), share_replay=("t_rp", "mean"), q_live=("q_live", "mean"), q_replay=("q_replay", "mean")).reset_index()
LV["q_diff"] = LV.q_live - LV.q_replay
LV.to_csv(out / "live_vs_replay_by_policy.csv", index=False)
say(LV.groupby("method")[["changed", "to_teacher", "to_student"]].sum().to_string())
say("mean quality difference live-replay per method (labels are for historical answers): " + str(LV.groupby("method").q_diff.mean().round(5).to_dict()))
mm = chk[chk.changed]
MB = mm.groupby(["method", "stage", "st_rp", "text_identical_to_historical"], dropna=False).size().rename("rows").reset_index()
MB.to_csv(out / "mismatch_breakdown.csv", index=False)
say("\n== changed rows by method, live stage, replay stage, text identical to historical")
say(MB.to_string(index=False))
say("share of rows with text_identical_to_historical==True among all / changed: " + f"{chk.text_identical_to_historical.mean():.4f} / {mm.text_identical_to_historical.mean():.4f}")
try:
    sc = pd.read_parquet(TRAIN_SCORED)
    say(f"\n== side check: scored_train rows={len(sc)}, finish_length==1: {int((sc.finish_length > 0).sum())}, any flag: {int(((sc.finish_length > 0) | (sc.finish_error > 0) | (sc.empty_answer > 0) | (sc.confidence_missing > 0)).sum())}; gate fit_rows were 12946")
except Exception as e:
    say("side check failed: " + repr(e))
json.dump({"experiment": "12B", "test_read": True, "purpose": "post-hoc diagnostics of frozen policies", "policies_changed": False, "thresholds_reestimated": False,
           "models_trained": 0, "bootstrap": 300, "seed_boot": 11, "critical_definition": "acceptable_T and not acceptable_S", "wasted_definition": "teacher called and q_T - q_S <= 0",
           "inputs": {k: [str(v), sha(v)] for k, v in {"frozen": FZ, "replay": RPL, "labels": LAB, "policy_runs": LIVE / "policy_runs.parquet", "requests": LIVE / "requests.parquet"}.items()},
           "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
(out / "SEND_BACK.txt").write_text("\n".join(log) + "\n")
say("\nRUN: " + str(out))
