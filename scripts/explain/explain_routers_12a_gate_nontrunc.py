import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
src = open("scripts/explain/explain_routers_12a.py").read().split('out = ROOT / "artifacts/explainability/12A"')[0]
exec(compile(src, "12a_head", "exec"))
from datetime import datetime, timezone
kind, fn, pipe, ref = SPEC["gate_PROMPT_SGO"]
keep = post[:, updater.FEATURES.index("finish_length")] == 0
X = MATS["POST"][keep]; Dk = D[keep]; clk = cluster[keep]; cols = COLS["POST"]; nk = len(Dk)
print("rows kept:", nk, "of", len(D), "| mean delta kept:", round(Dk.mean(), 4))
LEN = ["sgo_char_count", "sgo_word_count", "output_token_count", "logprob_count"]
FLAG = ["confidence_missing", "finish_length", "finish_error", "empty_answer"]
groups = {}
for j, c in enumerate(cols):
    g = ("SGO_len" if c in LEN else "SGO_flags" if c in FLAG else "SGO_conf") if j < len(updater.FEATURES) else group_of("POST", j, c)
    groups.setdefault(g, []).append(j)
def gain_only(s, Dv, b):
    m = len(Dv); k = max(1, int(round(b * m)))
    top = np.argpartition(-s, k - 1)[:k]
    return (Dv[top].sum() - k * Dv.mean()) / m
BUD = [0.2, 0.5]
members = [np.flatnonzero(clk == c) for c in np.unique(clk)]
brng = np.random.default_rng(7)
boot_sets = [np.concatenate([members[c] for c in brng.integers(0, len(members), len(members))]) for _ in range(500)]
mu = X.mean(axis=0); s0 = fn(X); rows = []
SGO = ["SGO_len", "SGO_conf", "SGO_flags"]
variants = {"full": list(groups), "only_E": ["E"], "only_SGO": SGO, "without_SGO": ["B", "E"], "only_SGO_conf": ["SGO_conf"], "only_SGO_len": ["SGO_len"],
            "without_SGO_conf": [g for g in groups if g != "SGO_conf"], "without_SGO_len": [g for g in groups if g != "SGO_len"],
            "without_B": [g for g in groups if g != "B"], "E+SGO_conf": ["E", "SGO_conf"]}
sc = {}
for v, keepg in variants.items():
    Xv = np.tile(mu, (nk, 1))
    for g in keepg: Xv[:, groups[g]] = X[:, groups[g]]
    sc[v] = fn(Xv)
for b in BUD:
    gf = gain_only(sc["full"], Dk, b); bf = np.array([gain_only(sc["full"][ix], Dk[ix], b) for ix in boot_sets])
    for v, s in sc.items():
        g0 = gain_only(s, Dk, b); bv = np.array([gain_only(s[ix], Dk[ix], b) for ix in boot_sets]); d = bv - bf
        rows.append({"kind": "ablation", "name": v, "budget": b, "gain": g0, "ci95_lo": np.percentile(bv, 2.5), "ci95_hi": np.percentile(bv, 97.5),
                     "diff_vs_full": g0 - gf, "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5), "spearman": spearmanr(s, Dk)[0]})
NP = 30; rng = np.random.default_rng(20261209); perms = np.stack([rng.permutation(nk) for _ in range(NP)])
for gname, gl in {"SGO": SGO, "B": ["B"], "E": ["E"]}.items():
    js = sum((groups[g] for g in gl), []); arr = np.empty((NP, nk))
    for p in range(NP):
        Xp = X.copy(); Xp[:, js] = X[perms[p]][:, js]; arr[p] = fn(Xp)
    for b in BUD:
        gb = gain_only(s0, Dk, b); drops = np.array([gb - gain_only(arr[p], Dk, b) for p in range(NP)])
        bt = [gain_only(s0[ix], Dk[ix], b) - np.mean([gain_only(arr[p][ix], Dk[ix], b) for p in range(10)]) for ix in boot_sets]
        rows.append({"kind": "permutation", "name": gname, "budget": b, "gain": gb, "importance": drops.mean(), "ci95_lo": np.percentile(bt, 2.5), "ci95_hi": np.percentile(bt, 97.5), "share_of_gain": drops.mean() / gb})
R = pd.DataFrame(rows)
out = ROOT / "artifacts/explainability/12A" / datetime.now(timezone.utc).strftime("gate_nontrunc_%Y%m%dT%H%M%S_%fZ"); out.mkdir(parents=True)
R.to_csv(out / "gate_nontrunc.csv", index=False)
json.dump({"experiment": "12A-gate-nontrunc", "split": "val", "rows": int(nk), "test_read": False, "models_trained": 0, "filter": "finish_length == 0", "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
txt = R.round(4).to_string(index=False) + "\nRUN: " + str(out); print(txt); (out / "SEND_BACK.txt").write_text(txt + "\n")
