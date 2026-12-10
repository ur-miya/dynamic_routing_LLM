import os
from datetime import datetime, timezone
src = open("scripts/cost_10b_routellm_12d.py").read().split('Tm = tot("measured")')[0]
exec(compile(src, "cost_head", "exec"))
gs = gen / 1000; tm = tms["measured"].to_numpy() / 1000; ot = req["output_tokens"].to_numpy(float)
pols = ["routellm_bert__0.30", "routellm_bert__0.50", "routellm_bert__0.65", "direct_LR_BE__0.30", "direct_LR_BE__0.50",
        "direct_LR_BEU__0.50", "direct_Ridge_BE__0.50", "direct_Ridge_BEU__0.50"]
rows = []
for pid in pols:
    f = F[pid].to_numpy().astype(bool)
    rows.append({"policy_id": pid, "share": f.mean(), "student_gen_s_teacher_routed": gs[f].mean(), "student_gen_s_kept": gs[~f].mean(),
                 "teacher_s_teacher_routed": tm[f].mean(), "student_out_tokens_teacher_routed": ot[f].mean(), "student_out_tokens_kept": ot[~f].mean(),
                 "selection_effect_s": (f * (tm - gs)).mean() - f.mean() * (tm - gs).mean()})
rows.append({"policy_id": "ALL_REQUESTS", "share": 1.0, "student_gen_s_teacher_routed": gs.mean(), "student_gen_s_kept": np.nan,
             "teacher_s_teacher_routed": tm.mean(), "student_out_tokens_teacher_routed": ot.mean(), "student_out_tokens_kept": np.nan, "selection_effect_s": 0.0})
R_ = pd.DataFrame(rows)
out = ROOT / "artifacts/analysis/12D" / datetime.now(timezone.utc).strftime("selection_%Y%m%dT%H%M%S_%fZ"); out.mkdir(parents=True)
R_.to_csv(out / "selection_effect.csv", index=False)
txt = R_.round(3).to_string(index=False) + "\nRUN: " + str(out)
(out / "SEND_BACK.txt").write_text(txt + "\n"); print(txt)
