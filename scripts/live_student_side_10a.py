#!/usr/bin/env python3
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, pyarrow.parquet as pq, yaml

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

FREEZE = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
FREEZE_SHA = "c73580e80d7896f6fb5bc2bb59809b5274e6ae028f3a4cfdf20c94e9c0979380"
T = ROOT / "artifacts/test_replay/frozen_v3"
PROVIDERS = {"base": "base", "embedding": "embedding", "uncertainty": "uncertainty",
             "generation_backend": "generation", "scoring_backend": "scoring"}
TEACHER = "teacher_backend"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(p, v):
    p = Path(p); t = p.with_name(p.name + ".tmp")
    t.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n"); os.replace(t, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int); ap.add_argument("--resume")
    ap.add_argument("--part-size", type=int, default=25); ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args()
    if sha(FREEZE) != FREEZE_SHA:
        raise ValueError("Frozen registry changed")
    frozen = json.loads(FREEZE.read_text())
    policies = frozen["policies"]; prethreshold = frozen["routing_protocol"]["prethreshold"]
    assert len(policies) == 37

    pre = json.loads((T / "preflight_20261124T200030_635202Z/manifest.json").read_text())
    eligible = pd.read_parquet(pre["eligible_output"]["path"])
    ids_all = eligible["pair_id"].tolist()
    replay = Path((T / "latest_replay.txt").read_text().strip())
    ids_run = ids_all[:a.limit] if a.limit else ids_all
    inputs = {k: sha(p) for k, p in {
        "freeze": FREEZE, "eligible": pre["eligible_output"]["path"], "processed": "data/processed/test.jsonl",
        "replay_decisions": replay / "test_decisions.parquet", "replay_scores": replay / "test_scores.parquet",
        "script": __file__, "wiring": "src/generation/runtime_wiring_v3.py",
        "backends": "src/generation/runtime_backends_v3.py", "stages": "src/generation/runtime_stages_v3.py"}.items()}

    from src.generation.io_utils import ids as ident, messages
    raw = {}
    for line in open("data/processed/test.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line); raw[ident(r)["pair_id"]] = r
    hist = pd.read_parquet("data/generations/test_generations.parquet",
        columns=["pair_id", "SGO", "student_output_token_ids"]).set_index("pair_id")
    rscores = pd.read_parquet(replay / "test_scores.parquet").set_index("pair_id")

    if a.resume:
        root = Path(a.resume).resolve(); m = json.loads((root / "manifest.json").read_text())
        if m["inputs"] != inputs or m["ids"] != len(ids_run):
            raise ValueError("Resume input/scope mismatch")
    else:
        root = ROOT / "artifacts/benchmark_v3/live_10a" / datetime.now(timezone.utc).strftime(
            ("smoke_" if a.limit else "run_") + "%Y%m%dT%H%M%S_%fZ")
        root.mkdir(parents=True)
        m = {"status": "running", "stage": "10A_student_side_live", "teacher_backend": "explicit_stub",
             "teacher_api_called": False, "inputs": inputs, "ids": len(ids_run), "limit": a.limit, "test_read": True}
    (root / "parts").mkdir(exist_ok=True); dump(root / "manifest.json", m)
    (root.parent / "latest_attempt.txt").write_text(str(root) + "\n")
    print("RUN:", root, flush=True)

    P = a.part_size
    parts = [(k, ids_run[k * P:(k + 1) * P]) for k in range((len(ids_run) + P - 1) // P)]
    pending = [x for x in parts if not (root / "parts" / f"req_{x[0]:05d}.parquet").exists()]
    print(f"PARTS: done={len(parts)-len(pending)} pending={len(pending)}", flush=True)

    if pending:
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
        matrix, _ = load_matrix_v3(FREEZE,
            base_path="data/features/prompt/base_test.parquet",
            embedding_path="data/features/prompt/embeddings_test.parquet",
            uncertainty_path="data/features/prompt/uncertainty_test.parquet")

        state = {}
        sync = torch.cuda.synchronize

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
            generate=generate,
            score_post=lambda g: once("scoring", lambda: score_backend(g)),
            teacher=lambda msgs: {"stub": True, "text": None},
            synchronize=sync)

        def process(pair):
            record = raw[pair]
            state.update(memo={}, dur={}, expected=messages(record, include_history=True, system_prompt=SYSTEM_PROMPT))
            torch.cuda.reset_peak_memory_stats()
            prow = []
            for pol in policies:
                res = wiring.run(record, pol, prethreshold=prethreshold)
                meas = res["runtime_measurements"]; counts, secs = meas["counts"], meas["seconds"]
                ms = sum(v for k, v in secs.items() if k not in PROVIDERS and k != TEACHER)
                ms += sum(state["dur"][PROVIDERS[k]] for k, c in counts.items() if k in PROVIDERS and c > 0)
                prow.append({"policy_id": pol["policy_id"], "pair_id": pair, "stage": res["stage"],
                             "teacher": bool(res["teacher"]), "student_needed": bool(res["student_needed"]),
                             **{"calls_" + k: v for k, v in res["calls"].items()}, "student_side_ms": ms * 1000})
            kind, b = state["memo"]["base"]; e = state["memo"]["embedding"][1]["prompt_embedding"]
            u = state["memo"]["uncertainty"][1]
            be = matrix.assemble_be(b, e); beu = matrix.assemble_beu(be, u)
            diff = max(abs(matrix.score_direct(mm, beu if mm.endswith("_BEU") else be) - float(rscores.loc[pair, mm]))
                       for mm in DIRECT_METHODS)
            d = {k: state["dur"].get(k) for k in ("base", "embedding", "uncertainty", "generation", "scoring")}
            g = state["memo"].get("generation", (None, None))[1]; s = state["memo"].get("scoring", (None, None))[1]
            req = {"pair_id": pair, **{k + "_ms": (v * 1000 if v is not None else None) for k, v in d.items()},
                   "direct_score_max_abs_diff": diff, "peak_alloc_gib": torch.cuda.max_memory_allocated() / 1024**3}
            if g is not None:
                req.update(input_tokens=g["input_tokens"], output_tokens=g["output_tokens"], finish_reason=g["finish_reason"],
                           text_identical_to_historical=g["text"] == hist.loc[pair, "SGO"],
                           ids_identical_to_historical=list(g["output_token_ids"]) == [int(x) for x in hist.loc[pair, "student_output_token_ids"]],
                           score_tokens=len(s["score_token_ids"]) if s else None)
            return req, prow

        for pair in ids_all[-a.warmup:]:
            process(pair)
        print("WARMUP: done", flush=True)
        for k, chunk in pending:
            reqs, prows = [], []
            for pair in chunk:
                r, p = process(pair); reqs.append(r); prows += p
            pd.DataFrame(prows).to_parquet(root / "parts" / f"pol_{k:05d}.parquet", index=False)
            tmp = root / "parts" / f"req_{k:05d}.parquet.tmp"
            pd.DataFrame(reqs).to_parquet(tmp, index=False); os.replace(tmp, root / "parts" / f"req_{k:05d}.parquet")
            print(f"CHECKPOINT: part {k+1}/{len(parts)}", flush=True)

    req = pd.concat([pd.read_parquet(root / "parts" / f"req_{k:05d}.parquet") for k, _ in parts], ignore_index=True)
    pol = pd.concat([pd.read_parquet(root / "parts" / f"pol_{k:05d}.parquet") for k, _ in parts], ignore_index=True)
    rep = pd.read_parquet(replay / "test_decisions.parquet").rename(columns={"teacher": "r_teacher", "student_needed": "r_student", "stage": "r_stage"})
    pol = pol.merge(rep, on=["policy_id", "pair_id"], how="left")
    prompt_only = pol["policy_id"].str.startswith("direct_") | (pol["policy_id"].str.startswith("hybrid_") & ((pol["stage"] == "pre_teacher") | (pol["r_stage"] == "pre_teacher")))
    pol["prompt_only"] = prompt_only
    pol["match"] = (pol["teacher"] == pol["r_teacher"]) & (pol["stage"] == pol["r_stage"])
    req.to_parquet(root / "requests.parquet", index=False); pol.to_parquet(root / "policy_runs.parquet", index=False)
    pm = pol[pol.prompt_only]["match"]; pg = pol[~pol.prompt_only]["match"]
    g = pol.groupby("policy_id")
    summ = pd.DataFrame({"n": g.size(), "student_ms_mean": g["student_side_ms"].mean(), "student_ms_p50": g["student_side_ms"].median(),
        "student_ms_p95": g["student_side_ms"].quantile(.95), "teacher_fraction_new": g["teacher"].mean(),
        "student_gen_fraction": g["student_needed"].mean(), "agree_replay": g["match"].mean()}).round(3)
    summ.to_csv(root / "policy_summary.csv")
    stage = req[["base_ms", "embedding_ms", "uncertainty_ms", "generation_ms", "scoring_ms", "peak_alloc_gib"]].describe(percentiles=[.5, .95]).loc[["count", "mean", "50%", "95%", "max"]].round(1)
    m.update(status="complete", requests=len(req), policy_rows=len(pol), prompt_only_mismatches=int((~pm).sum()),
             outputs={n: sha(root / n) for n in ("requests.parquet", "policy_runs.parquet", "policy_summary.csv")})
    dump(root / "manifest.json", m)
    txt = (f"RUN: {root}\nSTATUS: complete\nSMOKE: {bool(a.limit)}\nREQUESTS: {len(req)}\nPOLICY_ROWS: {len(pol)}\n"
           f"PROMPT_ONLY_DECISION_MISMATCHES: {int((~pm).sum())} of {len(pm)}\n"
           f"POST_GENERATION_DECISION_AGREEMENT_WITH_REPLAY: {pg.mean():.3f} (informational: new sample)\n"
           f"DIRECT_SCORE_MAX_ABS_DIFF_VS_REPLAY: {req['direct_score_max_abs_diff'].max():.3e}\n"
           f"TEXT_IDENTICAL_TO_HISTORICAL: {req['text_identical_to_historical'].mean():.3f}\n"
           f"FINISH_LENGTH_SHARE: {(req['finish_reason'] == 'length').mean():.3f}\n"
           "TEACHER_API_CALLED: False\nTEACHER_BACKEND: explicit_stub\nSERVICE_BACKEND_INTEGRATION_VERIFIED: False\n"
           "OVERALL_PARITY_VERIFIED: False\n\n=== STAGE TIMES (ms; per request) ===\n" + stage.to_string() +
           "\n\n=== POLICIES (student-side only; teacher excluded) ===\n" + summ.to_string() + "\n")
    (root / "SEND_BACK.txt").write_text(txt); (root.parent / "latest_run.txt").write_text(str(root) + "\n")
    print(txt)


if __name__ == "__main__":
    main()
