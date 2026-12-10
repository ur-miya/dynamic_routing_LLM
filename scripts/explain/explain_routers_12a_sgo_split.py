import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
src = open("scripts/explain/explain_routers_12a.py").read().split('out = ROOT / "artifacts/explainability/12A"')[0]
exec(compile(src, "12a_head", "exec"))
from datetime import datetime, timezone

def gain_only(s, Dv, b):
    m = len(Dv); k = max(1, int(round(b * m)))
    top = np.argpartition(-s, k - 1)[:k]
    return (Dv[top].sum() - k * Dv.mean()) / m

members = [np.flatnonzero(cluster == c) for c in range(cluster.max() + 1)]
brng = np.random.default_rng(7)
boot_sets = [np.concatenate([members[c] for c in brng.integers(0, len(members), len(members))]) for _ in range(500)]

def run(name, X, fn, groups, variants):
    mu = X.mean(axis=0); sc = {}
    for v, keep in variants.items():
        Xv = np.tile(mu, (len(X), 1))
        for g in keep: Xv[:, groups[g]] = X[:, groups[g]]
        sc[v] = fn(Xv)
    out = []
    for b in [0.2, 0.5]:
        gf = gain_only(sc["full"], D, b)
        bf = np.array([gain_only(sc["full"][ix], D[ix], b) for ix in boot_sets])
        for v, s in sc.items():
            g0 = gain_only(s, D, b)
            bv = np.array([gain_only(s[ix], D[ix], b) for ix in boot_sets]); d = bv - bf
            out.append({"model": name, "variant": v, "budget": b, "gain": g0, "ci95_lo": np.percentile(bv, 2.5), "ci95_hi": np.percentile(bv, 97.5),
                        "diff_vs_full": g0 - gf, "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5), "spearman": spearmanr(s, D)[0]})
    return out

LEN = ["sgo_char_count", "sgo_word_count", "output_token_count", "logprob_count"]
FLAG = ["confidence_missing", "finish_length", "finish_error", "empty_answer"]
rows = []
kind, fn, pipe, ref = SPEC["gate_PROMPT_SGO"]; X = MATS["POST"]; cols = COLS["POST"]; groups = {}
for j, c in enumerate(cols):
    g = ("SGO_len" if c in LEN else "SGO_flags" if c in FLAG else "SGO_conf") if j < len(updater.FEATURES) else group_of("POST", j, c)
    groups.setdefault(g, []).append(j)
print({g: len(v) for g, v in groups.items()})
variants = {"full": list(groups)}
for g in groups:
    variants["only_" + g] = [g]; variants["without_" + g] = [h for h in groups if h != g]
variants["E+SGO_conf"] = ["E", "SGO_conf"]; variants["E+SGO_len"] = ["E", "SGO_len"]; variants["SGO_len+SGO_conf"] = ["SGO_len", "SGO_conf"]
rows += run("gate_PROMPT_SGO", X, fn, groups, variants)
for name in ["direct_LR_BE", "direct_LR_BEU", "direct_Ridge_BE", "direct_Ridge_BEU"]:
    kind, fn, pipe, ref = SPEC[name]; X = MATS[kind]; groups = {}
    for j, c in enumerate(COLS[kind]): groups.setdefault(group_of(kind, j, c), []).append(j)
    v = {"full": list(groups), "only_E": ["E"], "without_B": [g for g in groups if g != "B"]}
    if "U" in groups: v["without_U"] = [g for g in groups if g != "U"]
    rows += run(name, X, fn, groups, v)
R = pd.DataFrame(rows)
out = ROOT / "artifacts/explainability/12A" / datetime.now(timezone.utc).strftime("sgo_split_%Y%m%dT%H%M%S_%fZ")
out.mkdir(parents=True); R.to_csv(out / "paired_ablation_val.csv", index=False)
json.dump({"experiment": "12A-sgo-split", "split": "val", "test_read": False, "models_trained": 0, "replacement": "column mean on val",
           "bootstrap": 500, "seed_boot": 7, "sgo_len": LEN, "sgo_flags": FLAG, "script_sha256": sha(__file__)}, open(out / "manifest.json", "w"), indent=2)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
print(R.round(4).to_string(index=False)); print("RUN:", out)
