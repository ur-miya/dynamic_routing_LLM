import argparse, asyncio, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import httpx, numpy as np, pandas as pd, yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from src.generation.io_utils import read_jsonl, messages, ids as row_ids
from src.generation.runtime_teacher_v3 import MeasuredTeacherV3

ap = argparse.ArgumentParser()
ap.add_argument("--env-file", default=".env.teacher_standin"); ap.add_argument("--limit", type=int)
ap.add_argument("--concurrency", type=int, default=2); ap.add_argument("--resume")
a = ap.parse_args()

EMPTY_THINK = "<think>\n\n</think>\n\n"
B = ROOT / "artifacts/benchmark_v3"
gc = yaml.safe_load(open("configs/generation.yaml")); cfg = yaml.safe_load(open("configs/models.yaml"))["teacher"]
os.environ.update({k: v for k, v in dotenv_values(a.env_file).items() if k.startswith("TEACHER_") and v is not None})


class Prefill(MeasuredTeacherV3):
    def render(self, messages, add_generation_prompt=True):
        s = super().render(messages, add_generation_prompt)
        return s + EMPTY_THINK if add_generation_prompt else s


local = threading.local()


def client():
    if not hasattr(local, "c"):
        local.c = Prefill(cfg, env_file=None)
    return local.c


def work(pid, msgs):
    try:
        o = client()(msgs); raw = o["text"]
        return {"pair_id": pid, "status": "ok", "text_raw": raw, "text": EMPTY_THINK + raw, "finish_reason": o["finish_reason"],
                "latency_ms": o["latency_ms"], "request_ms": o["request_ms"], "attempts": o["attempts"], "errors": o["errors"],
                "input_tokens": o["input_tokens"], "output_tokens": o["output_tokens"], "served_model": o["served_model"],
                "finished_utc": datetime.now(timezone.utc).isoformat()}
    except Exception as e:
        return {"pair_id": pid, "status": "error", "error": str(e)[:300], "finished_utc": datetime.now(timezone.utc).isoformat()}


def load(base):
    d = {"t": time.time()}
    try:
        for l in httpx.get(base + "/metrics", timeout=5).text.splitlines():
            if l.startswith("vllm:num_requests_running"):
                d["running"] = float(l.rsplit(" ", 1)[1])
            elif l.startswith("vllm:num_requests_waiting{") and "reason" not in l:
                d["waiting"] = float(l.rsplit(" ", 1)[1])
    except Exception as e:
        d["error"] = type(e).__name__
    return d


pre = json.loads(Path("artifacts/test_replay/frozen_v3/preflight_20261124T200030_635202Z/manifest.json").read_text())
el = pd.read_parquet(pre["eligible_output"]["path"])["pair_id"].tolist()
if a.limit:
    el = el[:a.limit]
rows = {row_ids(r)["pair_id"]: r for r in read_jsonl(gc["input_pattern"].format(split="test"), None)}
assert all(p in rows for p in el), "eligible pair_id missing from test.jsonl"

ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
out = Path(a.resume) if a.resume else B / "live_10b_standin" / (("smoke_" if a.limit else "run_") + ts)
out.mkdir(parents=True, exist_ok=True)
(B / "live_10b_standin" / "latest_attempt.txt").write_text(str(out))
res_path = out / "results.jsonl"
done = set()
if res_path.exists():
    for l in res_path.read_text().splitlines():
        r = json.loads(l)
        if r["status"] == "ok":
            done.add(r["pair_id"])
c0 = client(); base = c0.base_url
pf = asyncio.run(c0.preflight()); print("PREFLIGHT:", json.dumps(pf, ensure_ascii=False))
todo = [p for p in el if p not in done]; __import__('random').Random(42).shuffle(todo); print(f"requests={len(el)} done={len(done)} todo={len(todo)} -> {out}", flush=True)

fh = open(res_path, "a"); lh = open(out / "load.jsonl", "a"); t0 = time.time()
with ThreadPoolExecutor(a.concurrency) as ex:
    futs = [ex.submit(work, p, messages(rows[p], gc.get("include_history", True), gc.get("system_prompt"))) for p in todo]
    for i, f in enumerate(as_completed(futs), 1):
        fh.write(json.dumps(f.result(), ensure_ascii=False) + "\n"); fh.flush(); os.fsync(fh.fileno())
        if i % 10 == 1:
            lh.write(json.dumps(load(base)) + "\n"); lh.flush()
        if i % 50 == 0:
            print(f"{i}/{len(todo)} elapsed={time.time()-t0:.0f}s", flush=True)
fh.close(); lh.close()

df = pd.DataFrame([json.loads(l) for l in res_path.read_text().splitlines()]).drop_duplicates("pair_id", keep="last")
ok = df[df.status == "ok"].copy(); n_err = int((df.status != "ok").sum())
complete = len(ok) == len(el) and n_err == 0
h = pd.read_parquet("data/generations/test_generations.parquet", columns=["pair_id", "teacher_output_tokens", "teacher_latency_ms",
                    "teacher_finish_reason", "teacher_cache_hit"]).set_index("pair_id").loc[ok.pair_id]
q = lambda x: f"mean={np.mean(x):.1f} p50={np.median(x):.1f} p95={np.quantile(x, .95):.1f}"
mt = ok.request_ms / ok.output_tokens
hu = h[~h.teacher_cache_hit.astype(bool)]; hmt = (hu.teacher_latency_ms / hu.teacher_output_tokens)[hu.teacher_output_tokens >= 50]
lines = [f"RUN: {out}", f"STATUS: {'complete' if complete else 'INCOMPLETE'}", f"SMOKE: {bool(a.limit)}",
         f"REQUESTS: {len(el)}  OK: {len(ok)}  ERRORS: {n_err}", "TEACHER_BACKEND: standin (not the historical teacher)",
         f"SERVED_MODEL: {ok.served_model.mode().iat[0] if len(ok) else None}",
         f"RETRIED_REQUESTS: {int((ok.attempts > 1).sum())}  MAX_ATTEMPTS: {int(ok.attempts.max()) if len(ok) else 0}",
         f"THINK_TAG_IN_RAW_SHARE: {ok.text_raw.str.contains('<think').mean():.3f}",
         f"FINISH_LENGTH_SHARE: standin={(ok.finish_reason == 'length').mean():.3f} historical={(h.teacher_finish_reason == 'length').mean():.3f}",
         f"OUTPUT_TOKENS standin: {q(ok.output_tokens)}", f"OUTPUT_TOKENS historical(32B): {q(h.teacher_output_tokens)}",
         f"REQUEST_MS standin: {q(ok.request_ms)}", f"LATENCY_MS_incl_retries standin: {q(ok.latency_ms)}",
         f"REQUEST_MS historical uncached(32B): {q(hu.teacher_latency_ms)}",
         f"MS_PER_TOKEN(>=50 tok) median: standin={mt[ok.output_tokens >= 50].median():.1f} historical_uncached={hmt.median():.1f}",
         f"WALL_S: {time.time()-t0:.0f}"]
(out / "SEND_BACK.txt").write_text("\n".join(lines) + "\n")
json.dump({"status": "complete" if complete else "incomplete", "limit": a.limit, "requests": len(el), "ok": len(ok), "errors": n_err,
           "substitution": "stand-in teacher; historical teacher was Qwen3-32B; no judge; no quality labels",
           "no_think_method": "soft switch /no_think + prefilled empty think block", "params": {"max_new_tokens": 512, "temperature": 0.0,
           "top_p": 1.0, "stop": ["<|im_end|>", "<|endoftext|>"]}, "preflight": pf, "results_sha256": hashlib.sha256(res_path.read_bytes()).hexdigest(),
           "teacher_api_called": True, "service_backend_integration_verified": False}, open(out / "manifest.json", "w"), indent=2)
if complete:
    (B / "live_10b_standin" / "latest_run.txt").write_text(str(out))
print("\n".join(lines))
