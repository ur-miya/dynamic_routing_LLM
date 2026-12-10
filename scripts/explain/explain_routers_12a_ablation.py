import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
src = open("scripts/explain/explain_routers_12a.py").read().split('out = ROOT / "artifacts/explainability/12A"')[0]
exec(compile(src, "12a_head", "exec"))

print("== ColumnTransformer layout (check of positional name mapping)")
for nm in ["direct_LR_BE", "direct_Ridge_BE"]:
    ct = SPEC[nm][2].steps[0][1]
    for t in ct.transformers_:
        cols = t[2]
        desc = (len(cols), list(cols)[:2], list(cols)[-2:]) if hasattr(cols, "__len__") and not isinstance(cols, str) else cols
        print(nm, t[0], type(t[1]).__name__, desc)

def gain_only(s, Dv, b):
    m = len(Dv); k = max(1, int(round(b * m)))
    top = np.argpartition(-s, k - 1)[:k]
    return (Dv[top].sum() - k * Dv.mean()) / m

members = [np.flatnonzero(cluster == c) for c in range(cluster.max() + 1)]
brng = np.random.default_rng(7)
boot_sets = [np.concatenate([members[c] for c in brng.integers(0, len(members), len(members))]) for _ in range(500)]
rows = []
for name, (kind, fn, pipe, ref) in SPEC.items():
    X = MATS[kind]; cols = COLS[kind]; groups = {}
    for j, c in enumerate(cols): groups.setdefault(group_of(kind, j, c), []).append(j)
    mu = X.mean(axis=0)
    variants = {"full": list(groups)}
    for g in groups:
        variants["only_" + g] = [g]
        variants["without_" + g] = [h for h in groups if h != g]
    for vname, keep in variants.items():
        Xv = np.tile(mu, (len(X), 1))
        for g in keep: Xv[:, groups[g]] = X[:, groups[g]]
        s = fn(Xv)
        for b in [0.2, 0.5]:
            boots = [gain_only(s[ix], D[ix], b) for ix in boot_sets]
            rows.append({"model": name, "variant": vname, "budget": b, "gain_over_random": gain_only(s, D, b),
                         "ci95_lo": np.percentile(boots, 2.5), "ci95_hi": np.percentile(boots, 97.5), "spearman": spearmanr(s, D)[0]})
R = pd.DataFrame(rows)
from datetime import datetime, timezone
out = ROOT / "artifacts/explainability/12A" / datetime.now(timezone.utc).strftime("ablation_%Y%m%dT%H%M%S_%fZ")
out.mkdir(parents=True); R.to_csv(out / "mean_ablation_val.csv", index=False)
json.dump({"experiment": "12A-ablation", "split": "val", "test_read": False, "models_trained": 0, "replacement": "column mean on val",
           "bootstrap": 500, "seed_boot": 7, "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(R.round(4).to_string(index=False)); print("RUN:", out)
