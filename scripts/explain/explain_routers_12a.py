import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import hashlib, importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from scipy.stats import spearmanr

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT)]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def load_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod); return mod

FZP = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
records = json.load(open(FZP))["policies"]; assert len(records) == 37
model_inputs = {}
def bundle(method):
    rec = next(x for x in records if x["method"] == method)
    assert sha(rec["model"]["path"]) == rec["model"]["sha256"], "model sha mismatch: " + method
    model_inputs[method] = rec["model"]
    return joblib.load(rec["model"]["path"])

RP = ROOT / "artifacts/scoring_v3/validation_replay_v1/run_20261115T131250_734451Z"
SCORED = ROOT / "artifacts/scoring_v3/rescored_v1/run_20261115T123722_934796Z/scored_val.parquet"
LABELS = ROOT / "data/labeled/weak_v1/val_labeled.parquet"
gold = pd.read_parquet(RP / "val_decisions.parquet")

regression = load_local("reg12a", ROOT / "scripts/experiment_pregen_regression_v1.py")
pool = regression.p; r = pool.r
updater = load_local("upd12a", ROOT / "scripts/update_gates_replay_v3.py")
B = {m: bundle(m) for m in ["direct_LR_BE", "direct_LR_BEU", "direct_Ridge_BE", "direct_Ridge_BEU", "cascade_A"]}
config = B["direct_Ridge_BE"]["config"]; dim = B["direct_Ridge_BE"]["embedding_dim"]
data = pool.load_data(config, "val", expected_dim=dim)
assert data["meta"][r.KEYS].equals(gold[r.KEYS]), "population differs"
be = pool.feature_matrix(data, "MLP_BE"); beu = pool.feature_matrix(data, "LR_BEU")
names_be = list(pool.feature_names("MLP_BE", dim)); names_beu = list(pool.feature_names("LR_BEU", dim))
scored = updater.align_scored(gold, pd.read_parquet(SCORED))
post = scored[updater.FEATURES].to_numpy(float)
lab = pd.read_parquet(LABELS, columns=["pair_id", "prompt_id", "q_S", "q_T", "label"]).set_index("pair_id").loc[gold.pair_id]
qS = lab.q_S.to_numpy(float); qT = lab.q_T.to_numpy(float); D = qT - qS
cluster = pd.factorize(lab.prompt_id.astype(str))[0]; n = len(D)
hard = r.CLASSES.index("hard"); easy = r.CLASSES.index("easy")
base_set = set(B["direct_LR_BE"]["base_columns"])

SPEC = {
 "direct_LR_BE": ("BE", lambda X: r.probabilities(B["direct_LR_BE"]["estimator"], X)[:, hard], B["direct_LR_BE"]["estimator"], "score_direct_LR_BE"),
 "direct_LR_BEU": ("BEU", lambda X: pool.mean_probabilities(B["direct_LR_BEU"]["models"], X)[:, hard], B["direct_LR_BEU"]["models"][0], "score_direct_LR_BEU"),
 "direct_Ridge_BE": ("BE", lambda X: B["direct_Ridge_BE"]["model"].predict(X), B["direct_Ridge_BE"]["model"], "score_direct_Ridge_BE"),
 "direct_Ridge_BEU": ("BEU", lambda X: B["direct_Ridge_BEU"]["model"].predict(X), B["direct_Ridge_BEU"]["model"], "score_direct_Ridge_BEU"),
 "gate_PROMPT_SGO": ("POST", lambda X: B["cascade_A"]["model"].predict(X), B["cascade_A"]["model"], "score_cascade_A"),
}
MATS = {"BE": be, "BEU": beu, "POST": np.concatenate([post, be], axis=1)}
COLS = {"BE": names_be, "BEU": names_beu, "POST": list(updater.FEATURES) + names_be}

def group_of(kind, j, name):
    if kind == "POST" and j < len(updater.FEATURES): return "SGO"
    if name in base_set: return "B"
    if name.startswith("student_") or name.startswith("log1p_student_"): return "U"
    return "E"

out = ROOT / "artifacts/explainability/12A" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
out.mkdir(parents=True, exist_ok=False)
log = []
def say(s=""):
    print(s, flush=True); log.append(s)

say("== reproduction check vs val_decisions.parquet")
for name, (kind, fn, pipe, ref) in SPEC.items():
    if ref not in gold.columns:
        raise SystemExit("column " + ref + " not in val_decisions: " + str(list(gold.columns)))
    d = float(np.max(np.abs(fn(MATS[kind]) - gold[ref].to_numpy(float))))
    say(f"{name}: max_abs_diff={d:.3e}")
    if d > 1e-9: raise SystemExit("score reproduction failed for " + name)

def gain_at(s, Dv, b):
    m = len(Dv); k = max(1, int(round(b * m)))
    top = np.argpartition(-s, k - 1)[:k]
    return (Dv[top].sum() - k * Dv.mean()) / m, (qS_mean_cache(Dv) if False else 0.0)

def gain_only(s, Dv, b):
    m = len(Dv); k = max(1, int(round(b * m)))
    top = np.argpartition(-s, k - 1)[:k]
    return (Dv[top].sum() - k * Dv.mean()) / m

BUD = [0.2, 0.5]; NP = 30; NPB = 10; BN = 500
rng = np.random.default_rng(20261209)
perms = np.stack([rng.permutation(n) for _ in range(NP)])
members = [np.flatnonzero(cluster == c) for c in range(cluster.max() + 1)]
brng = np.random.default_rng(7)
boot_sets = [np.concatenate([members[c] for c in brng.integers(0, len(members), len(members))]) for _ in range(BN)]

base_rows, imp_rows, grp_rows = [], [], []
for name, (kind, fn, pipe, ref) in SPEC.items():
    X = MATS[kind]; cols = COLS[kind]; groups = {}
    for j, c in enumerate(cols): groups.setdefault(group_of(kind, j, c), []).append(j)
    say(f"== {name}: matrix {X.shape}, groups " + str({g: len(v) for g, v in groups.items()}))
    s0 = fn(X); rho0 = spearmanr(s0, D)[0]
    permscores = {}
    for g, js in groups.items():
        arr = np.empty((NP, n))
        for p in range(NP):
            Xp = X.copy(); Xp[:, js] = X[perms[p]][:, js]; arr[p] = fn(Xp)
        permscores[g] = arr
    for b in BUD:
        gb = gain_only(s0, D, b); k = int(round(b * n)); top = np.argpartition(-s0, k - 1)[:k]
        base_rows.append({"model": name, "budget": b, "gain_over_random": gb, "row_quality": (qS.sum() + D[top].sum()) / n, "spearman_score_delta": rho0})
        for g, arr in permscores.items():
            drops = np.array([gb - gain_only(arr[p], D, b) for p in range(NP)])
            rho_drop = rho0 - np.mean([spearmanr(arr[p], D)[0] for p in range(NP)])
            boots = []
            for ix in boot_sets:
                Dv = D[ix]; bb = gain_only(s0[ix], Dv, b)
                boots.append(bb - np.mean([gain_only(arr[p][ix], Dv, b) for p in range(NPB)]))
            imp_rows.append({"model": name, "group": g, "n_features": len(groups[g]), "budget": b, "importance": drops.mean(), "sd_over_permutations": drops.std(),
                             "ci95_lo": np.percentile(boots, 2.5), "ci95_hi": np.percentile(boots, 97.5), "share_of_gain": drops.mean() / gb, "spearman_drop": rho_drop})
    prefix = pipe[:-1]; Xt = prefix.transform(X); Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt, float)
    est = pipe.steps[-1][1]; coef = np.asarray(est.coef_)
    w = coef[hard] - coef[easy] if coef.ndim == 2 else coef
    try:
        tn = [str(x).split("__", 1)[-1] for x in prefix.get_feature_names_out()]
        named = len(tn) == len(cols) and set(tn) == set(cols)
    except Exception:
        tn, named = None, False
    names_t = tn if named else cols
    tbl = pd.DataFrame({"feature": names_t, "coef": w, "std_after_prep": Xt.std(axis=0)})
    tbl["contribution"] = tbl.coef * tbl.std_after_prep; tbl["abs_contribution"] = tbl.contribution.abs()
    gmap = {c: group_of(kind, j, c) for j, c in enumerate(cols)}
    tbl["group"] = [gmap.get(f, "?") for f in tbl.feature]
    tbl["name_mapping"] = "by_name" if named else "positional"
    tbl.sort_values("abs_contribution", ascending=False).to_csv(out / f"coefficients_{name}.csv", index=False)
    tot = float(np.std(Xt @ w))
    for g in groups:
        idx = [i for i, f in enumerate(names_t) if tbl.group[i] == g]
        grp_rows.append({"model": name, "group": g, "n_features": len(idx), "std_of_group_contribution": float(np.std(Xt[:, idx] @ w[idx])), "ratio_to_total_std": float(np.std(Xt[:, idx] @ w[idx])) / tot, "name_mapping": "by_name" if named else "positional"})
    say(f"   name_mapping={'by_name' if named else 'positional'}")

BASE = pd.DataFrame(base_rows); IMP = pd.DataFrame(imp_rows); GRP = pd.DataFrame(grp_rows)
BASE.to_csv(out / "baseline_val.csv", index=False); IMP.to_csv(out / "permutation_importance.csv", index=False); GRP.to_csv(out / "group_contribution.csv", index=False)
inputs = {"frozen": [str(FZP), sha(FZP)], "val_decisions": [str(RP / "val_decisions.parquet"), sha(RP / "val_decisions.parquet")],
          "scored_val": [str(SCORED), sha(SCORED)], "val_labeled": [str(LABELS), sha(LABELS)], "models": model_inputs}
json.dump({"experiment": "12A", "split": "val", "rows": n, "test_read": False, "models_trained": 0, "thresholds_reestimated": False,
           "permutations": NP, "bootstrap": BN, "bootstrap_permutations": NPB, "budgets": BUD, "seed_perm": 20261209, "seed_boot": 7,
           "sklearn": sklearn.__version__, "inputs": inputs, "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
say("\n== baseline on val (gain over random mixing at exact budget)"); say(BASE.round(4).to_string(index=False))
say("\n== group permutation importance (drop of gain, quality units)"); say(IMP.round(4).to_string(index=False))
say("\n== group contribution to linear score"); say(GRP.round(4).to_string(index=False))
for name in SPEC:
    t = pd.read_csv(out / f"coefficients_{name}.csv"); say(f"\n== top features {name}"); say(t.head(10)[["feature", "group", "coef", "contribution"]].round(4).to_string(index=False))
(out / "SEND_BACK.txt").write_text("\n".join(log) + "\n")
say("\nRUN: " + str(out))
