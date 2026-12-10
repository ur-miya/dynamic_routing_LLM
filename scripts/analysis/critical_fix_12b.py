import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path.cwd()
FZ = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
RPL = ROOT / "artifacts/test_replay/frozen_v3/replay_20261126T175353_373510Z/test_decisions.parquet"
pol = pd.DataFrame(json.load(open(FZ))["policies"])[["policy_id", "method", "budget_reference"]]
lab = pd.read_parquet(ROOT / "data/labeled/weak_v1/test_labeled.parquet")
lab = lab[lab.train_eligible.astype(bool)].set_index("pair_id")
dec = pd.read_parquet(RPL).merge(pol, on="policy_id"); pairs = lab.index.to_numpy(); n = len(pairs)
assert n == 1975 and len(dec) == 37 * n
crit = ((lab.acceptable_T == "yes") & (lab.acceptable_S == "no")).to_numpy()
print(pd.crosstab(lab.acceptable_T, lab.acceptable_S)); print("critical (T yes, S no):", int(crit.sum()), round(crit.mean(), 4))
rows, srows = [], []
for pid, g in dec.groupby("policy_id"):
    g = g.set_index("pair_id").loc[pairs]; t = g.teacher.to_numpy(bool); st = g.stage.to_numpy(str); m = pol[pol.policy_id == pid].iloc[0]
    rows.append({"policy_id": pid, "method": m.method, "budget_ref": m.budget_reference, "teacher_share": t.mean(), "critical_recall": (t & crit).sum() / crit.sum(),
                 "critical_precision": (t & crit).sum() / t.sum(), "critical_rate_overall": crit.mean(), "critical_missed": int(((~t) & crit).sum())})
    for s in np.unique(st):
        k = st == s; srows.append({"policy_id": pid, "stage": s, "n": int(k.sum()), "critical_rate": crit[k].mean()})
R = pd.DataFrame(rows); S = pd.DataFrame(srows)
out = ROOT / "artifacts/analysis/12B" / datetime.now(timezone.utc).strftime("critical_fix_%Y%m%dT%H%M%S_%fZ"); out.mkdir(parents=True)
R.to_csv(out / "critical_by_policy.csv", index=False); S.to_csv(out / "critical_by_stage.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
txt = "\n== critical metrics\n" + R.round(4).to_string(index=False) + "\n\n== critical rate by stage (hybrid/cascade)\n" + S[S.policy_id.str.startswith(("hybrid", "cascade"))].round(4).to_string(index=False)
print(txt); (out / "SEND_BACK.txt").write_text(txt + "\nRUN: " + str(out) + "\n"); print("RUN:", out)
