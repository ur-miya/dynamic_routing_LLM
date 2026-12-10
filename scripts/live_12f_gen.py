#!/usr/bin/env python3
from __future__ import annotations
import argparse, copy, hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
FREEZE = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
FREEZE_SHA = "c73580e80d7896f6fb5bc2bb59809b5274e6ae028f3a4cfdf20c94e9c0979380"
T = ROOT / "artifacts/test_replay/frozen_v3"
PROVIDERS = {"base": "base", "embedding": "embedding", "uncertainty": "uncertainty", "generation_backend": "generation", "scoring_backend": "scoring"}
TEACHER = "teacher_backend"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip().replace("\n", " | ")
    except Exception as e:
        return repr(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--subset-seed", type=int, default=20261210); ap.add_argument("--seeds", default="42,42,43"); ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args(); seeds = [int(x) for x in a.seeds.split(",")]
    if sha(FREEZE) != FREEZE_SHA:
        raise ValueError("Frozen registry changed")
    frozen = json.loads(FREEZE.read_text()); policies = frozen["policies"]; prethreshold = frozen["routing_protocol"]["prethreshold"]; assert len(policies) == 37
    pre = json.loads((T / "preflight_20261124T200030_635202Z/manifest.json").read_text())
    ids_all = pd.read_parquet(pre["eligible_output"]["path"])["pair_id"].tolist()
    replay = Path((T / "latest_replay.txt").read_text().strip())

    lab = pd.read_parquet("data/labeled/weak_v1/test_labeled.parquet", columns=["pair_id", "label", "student_finish_reason"]).set_index("pair_id").loc[ids_all]
    df = pd.DataFrame({"pair_id": ids_all, "stratum": (lab.label.astype(str) + "|" + (lab.student_finish_reason.astype(str) == "length").astype(str)).to_numpy()})
    frac = min(1.0, a.n / len(df)); chosen = set()
    for key, g in df.groupby("stratum"):
        chosen |= set(g.sample(n=min(len(g), max(1, int(round(len(g) * frac)))), random_state=a.subset_seed).pair_id)
    ids_run = [p for p in ids_all if p in chosen]
    print(f"SUBSET: {len(ids_run)} requests; strata sizes: {df.stratum.value_counts().to_dict()}", flush=True)

    from src.generation.io_utils import ids as ident, messages
    raw = {}
    for line in open("data/processed/test.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line); raw[ident(r)["pair_id"]] = r
    hist = pd.read_parquet("data/generations/test_generations.parquet", columns=["pair_id", "SGO", "student_output_token_ids"]).set_index("pair_id")
    rscores = pd.read_parquet(replay / "test_scores.parquet").set_index("pair_id")

    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU")
    if torch.cuda.mem_get_info(0)[0] < 30 * 1024**3:
        raise ValueError("At least 30 GiB free VRAM required")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from src.features.runtime_base_v3 import CanonicalBaseV3
    from src.features.runtime_embedding_v3 import CanonicalEmbeddingV3
    from src.features.runtime_uncertainty_v3 import CanonicalUncertaintyV3
    import src.generation.runtime_backends_v3 as RB
    from src.generation.runtime_backends_v3 import HistoricalGenerationV3, FP32PostScoringV3
    from src.generation.runtime_wiring_v3 import RuntimeWiringV3, load_matrix_v3
    from src.generation.runtime_matrix_v3 import DIRECT_METHODS
    from src.generation.runtime_stages_v3 import SYSTEM_PROMPT
    from src.models.student_client import StudentClient

    base = CanonicalBaseV3(); unc = CanonicalUncertaintyV3(); emb = CanonicalEmbeddingV3()
    gen_backend = HistoricalGenerationV3(unc.scorer.owner)
    cfg = copy.deepcopy(yaml.safe_load(open("configs/models.yaml"))["student"])
    cfg.update(dtype="float32", attn_implementation="eager", device_map={"": 0}, local_files_only=True)
    score_backend = FP32PostScoringV3(StudentClient(cfg, env_file=None))
    matrix, _ = load_matrix_v3(FREEZE, base_path="data/features/prompt/base_test.parquet",
                               embedding_path="data/features/prompt/embeddings_test.parquet", uncertainty_path="data/features/prompt/uncertainty_test.parquet")
    state = {}; sync = torch.cuda.synchronize

    def once(name, fn):
        memo = state["memo"]
        if name in memo:
            kind, val = memo[name]
            if kind == "exc":
                raise val
            return val
        sync(); t0 = time.perf_counter()
        try:
            val, kind = fn(), "ok"
        except Exception as exc:
            val, kind = exc, "exc"
        sync(); state["dur"][name] = time.perf_counter() - t0
        memo[name] = (kind, val)
        if kind == "exc":
            raise val
        return val

    def generate(msgs):
        if msgs != state["expected"]:
            raise ValueError("Generation messages differ")
        return once("generation", lambda: gen_backend(msgs))

    wiring = RuntimeWiringV3(
        matrix=matrix,
        base=SimpleNamespace(extract=lambda p, h: once("base", lambda: base.extract(p, h))),
        embedding=SimpleNamespace(extract=lambda p: once("embedding", lambda: emb.extract(p))),
        uncertainty=SimpleNamespace(extract=lambda p, h: once("uncertainty", lambda: unc.extract(p, h))),
        generate=generate, score_post=lambda g: once("scoring", lambda: score_backend(g)),
        teacher=lambda msgs: {"stub": True, "text": None}, synchronize=sync)

    def process(pair):
        record = raw[pair]
        state.update(memo={}, dur={}, expected=messages(record, include_history=True, system_prompt=SYSTEM_PROMPT))
        torch.cuda.reset_peak_memory_stats(); prow = []
        for pol in policies:
            res = wiring.run(record, pol, prethreshold=prethreshold)
            meas = res["runtime_measurements"]; counts, secs = meas["counts"], meas["seconds"]
            ms = sum(v for k, v in secs.items() if k not in PROVIDERS and k != TEACHER)
            ms += sum(state["dur"][PROVIDERS[k]] for k, c in counts.items() if k in PROVIDERS and c > 0)
            prow.append({"policy_id": pol["policy_id"], "pair_id": pair, "stage": res["stage"], "teacher": bool(res["teacher"]), "student_needed": bool(res["student_needed"]),
                         **{"calls_" + k: v for k, v in res["calls"].items()}, "student_side_ms": ms * 1000})
        kind, b = state["memo"]["base"]; e = state["memo"]["embedding"][1]["prompt_embedding"]; u = state["memo"]["uncertainty"][1]
        be = matrix.assemble_be(b, e); beu = matrix.assemble_beu(be, u)
        diff = max(abs(matrix.score_direct(mm, beu if mm.endswith("_BEU") else be) - float(rscores.loc[pair, mm])) for mm in DIRECT_METHODS)
        d = {k: state["dur"].get(k) for k in ("base", "embedding", "uncertainty", "generation", "scoring")}
        g = state["memo"].get("generation", (None, None))[1]; s = state["memo"].get("scoring", (None, None))[1]
        req = {"pair_id": pair, **{k + "_ms": (v * 1000 if v is not None else None) for k, v in d.items()},
               "direct_score_max_abs_diff": diff, "peak_alloc_gib": torch.cuda.max_memory_allocated() / 1024**3}
        if g is not None:
            req.update(input_tokens=g["input_tokens"], output_tokens=g["output_tokens"], finish_reason=g["finish_reason"],
                       text_identical_to_historical=g["text"] == hist.loc[pair, "SGO"],
                       ids_identical_to_historical=list(g["output_token_ids"]) == [int(x) for x in hist.loc[pair, "student_output_token_ids"]],
                       score_tokens=len(s["score_token_ids"]) if s else None,
                       text=g["text"], text_sha=hashlib.sha1(g["text"].encode()).hexdigest()[:16], ids_sha=hashlib.sha1(str(list(g["output_token_ids"])).encode()).hexdigest()[:16])
        return req, prow

    root = ROOT / "artifacts/benchmark_v3/live_12g" / f"{a.tag}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}"
    root.mkdir(parents=True); (root / "ids_run.txt").write_text("\n".join(ids_run) + "\n"); print("RUN:", root, flush=True)
    for pair in ids_all[-a.warmup:]:
        process(pair)
    print("WARMUP: done", flush=True)
    all_req, all_pol, passmeta = [], [], []
    for k, seed in enumerate(seeds):
        RB.GENERATION["seed"] = seed
        meta = {"pass": k, "seed": seed, "smi_before": smi(), "load_before": list(os.getloadavg()), "start_utc": datetime.now(timezone.utc).isoformat()}
        t0 = time.perf_counter(); reqs, prows = [], []
        for i, pair in enumerate(ids_run):
            r, p = process(pair); r["pass"] = k; r["seed"] = seed
            for x in p:
                x["pass"] = k
            reqs.append(r); prows += p
            if (i + 1) % 25 == 0:
                print(f"pass {k} seed {seed}: {i + 1}/{len(ids_run)} {time.perf_counter() - t0:.0f}s", flush=True)
        meta.update(wall_s=time.perf_counter() - t0, smi_after=smi(), load_after=list(os.getloadavg()))
        passmeta.append(meta); all_req += reqs; all_pol += prows
        pd.DataFrame(reqs).to_parquet(root / f"requests_pass{k}.parquet", index=False); pd.DataFrame(prows).to_parquet(root / f"policy_runs_pass{k}.parquet", index=False)

    R = pd.DataFrame(all_req); Pq = pd.DataFrame(all_pol)
    rep = pd.read_parquet(replay / "test_decisions.parquet").rename(columns={"teacher": "r_teacher", "student_needed": "r_student", "stage": "r_stage"})
    Pq = Pq.merge(rep, on=["policy_id", "pair_id"], how="left")
    Pq["method"] = Pq.policy_id.str.replace(r"__.*", "", regex=True)
    Pq["prompt_only"] = Pq.method.str.startswith("direct_") | (Pq.method.str.startswith("hybrid_") & ((Pq.stage == "pre_teacher") | (Pq.r_stage == "pre_teacher")))
    Pq["match_replay"] = (Pq.teacher == Pq.r_teacher) & (Pq.stage == Pq.r_stage)
    R.to_parquet(root / "requests_all.parquet", index=False); Pq.to_parquet(root / "policy_runs_all.parquet", index=False)
    stages = ["base_ms", "embedding_ms", "uncertainty_ms", "generation_ms", "scoring_ms"]
    S = pd.DataFrame([{"pass": k, "seed": int(g.seed.iloc[0]), "stage": s, "n": int(g[s].notna().sum()), "mean": g[s].mean(), "p50": g[s].median(), "p95": g[s].quantile(.95), "max": g[s].max()}
                      for k, g in R.groupby("pass") for s in stages])
    cv = S.groupby("stage")["mean"].agg(lambda x: x.std(ddof=1) / x.mean() if len(x) > 1 else np.nan).rename("cv_of_pass_means").reset_index()
    D = Pq.groupby(["pass", "prompt_only"]).match_replay.agg(["size", "mean"]).reset_index()
    I = R.groupby("pass").agg(text_identical_to_historical=("text_identical_to_historical", "mean"), ids_identical_to_historical=("ids_identical_to_historical", "mean"),
                              finish_length_share=("finish_reason", lambda x: (x == "length").mean()), direct_score_max_abs_diff=("direct_score_max_abs_diff", "max")).reset_index()
    cross = []
    br = R[R["pass"] == 0].set_index("pair_id"); bp = Pq[Pq["pass"] == 0].set_index(["policy_id", "pair_id"])
    for k in sorted(set(R["pass"]) - {0}):
        rk = R[R["pass"] == k].set_index("pair_id").loc[br.index]; pk = Pq[Pq["pass"] == k].set_index(["policy_id", "pair_id"]).loc[bp.index]
        chg = (pk.teacher != bp.teacher) | (pk.stage != bp.stage)
        by = chg.groupby(chg.index.get_level_values(0).str.replace(r"__.*", "", regex=True)).mean()
        cross.append({"pass": k, "seed": seeds[k], "seed_pass0": seeds[0], "kind": "TEXT", "value": float((rk.text_sha == br.text_sha).mean())})
        cross.append({"pass": k, "seed": seeds[k], "seed_pass0": seeds[0], "kind": "TOKEN_IDS", "value": float((rk.ids_sha == br.ids_sha).mean())})
        cross += [{"pass": k, "seed": seeds[k], "seed_pass0": seeds[0], "kind": "decision_change:" + m, "value": float(v)} for m, v in by.items()]
    C = pd.DataFrame(cross)
    for n_, t_ in [("stage_by_pass", S), ("stage_cv", cv), ("decisions_vs_replay", D), ("text_identity", I), ("cross_pass", C)]:
        t_.to_csv(root / f"{n_}.csv", index=False)
    json.dump({"experiment": "12G", "tag": a.tag, "subset_n": len(ids_run), "subset_seed": a.subset_seed, "ids_sha256": hashlib.sha256("\n".join(ids_run).encode()).hexdigest(),
               "seeds": seeds, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": torch.cuda.get_device_name(0), "passes": passmeta, "teacher_backend": "explicit_stub",
               "teacher_api_called": False, "test_read": True, "freeze": FREEZE_SHA, "script_sha256": sha(__file__)}, open(root / "manifest.json", "w"), indent=2)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    txt = (f"RUN: {root}\nGPU: {torch.cuda.get_device_name(0)} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} seeds={seeds} n={len(ids_run)}\n"
           + "\n".join(f"pass {m['pass']} seed {m['seed']}: wall {m['wall_s']:.0f}s load {m['load_before'][0]:.1f}->{m['load_after'][0]:.1f} | smi_before: {m['smi_before']} | smi_after: {m['smi_after']}" for m in passmeta)
           + "\n\n== stage latency by pass (ms)\n" + S.round(2).to_string(index=False) + "\n\n== coefficient of variation of pass means\n" + cv.round(4).to_string(index=False)
           + "\n\n== decisions vs replay by pass\n" + D.round(4).to_string(index=False) + "\n\n== text identity\n" + I.round(4).to_string(index=False)
           + "\n\n== cross-pass vs pass 0\n" + (C.round(4).to_string(index=False) if len(C) else "single pass") + "\n")
    (root / "SEND_BACK.txt").write_text(txt); print(txt)

if __name__ == "__main__":
    main()
