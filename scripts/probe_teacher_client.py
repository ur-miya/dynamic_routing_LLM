import argparse, asyncio, json, os, sys, tempfile
from pathlib import Path
import httpx, yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from src.models.teacher_client import TeacherClient

ap = argparse.ArgumentParser()
ap.add_argument("--env-file", required=True); ap.add_argument("--pick", type=int, default=0)
a = ap.parse_args()


def find(o, path, out):
    if isinstance(o, dict):
        if "base_url_env" in o and "model_env" in o:
            out.append((path, o))
        for k, v in o.items():
            find(v, f"{path}.{k}", out)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            find(v, f"{path}[{i}]", out)


found = []
for f in sorted(Path("configs").rglob("*.y*ml")):
    try:
        find(yaml.safe_load(f.read_text()), str(f), found)
    except Exception:
        pass
for i, (p, c) in enumerate(found):
    print(f"[{i}] {p}: {json.dumps(c, ensure_ascii=False)}")
if not found:
    sys.exit("teacher config not found under configs/")
cfg = dict(found[a.pick][1]); cfg["max_retries"] = 1

vals = {k: v for k, v in dotenv_values(a.env_file).items() if v is not None}
print("ENV_VARS_DIFFERENT_FROM_SHELL (names only):", [k for k, v in vals.items() if k in os.environ and os.environ[k] != v])
os.environ.update(vals)
client = TeacherClient(cfg, env_file=None, cache_path=str(Path(tempfile.mkdtemp()) / "probe.sqlite3"))
msgs = [{"role": "user", "content": "Объясни в трёх предложениях, чем отличается TCP от UDP."}]


async def main():
    print("PREFLIGHT:", json.dumps(await client.preflight(), ensure_ascii=False, indent=2))
    client.cache.get = lambda k: None
    rs = []
    for lp in (10, 0):
        try:
            rs = [await client.generate_one(msgs, 256, 0.0, 1.0, top_logprobs=lp) for _ in range(2)]
            print("TOP_LOGPROBS_USED:", lp); break
        except Exception as e:
            print(f"top_logprobs={lp} failed: {str(e)[:200]}")
    if not rs:
        return
    r = rs[0]; ct = (r["usage"] or {}).get("completion_tokens") or 0
    print(json.dumps({"latency_ms": [round(x["latency_ms"]) for x in rs], "usage": r["usage"], "finish": r["finish_reason"],
                      "ms_per_completion_token": round(r["latency_ms"] / ct, 1) if ct else None,
                      "deterministic": rs[0]["text"] == rs[1]["text"], "think_tag": "<think" in r["text"],
                      "token_scores": len(r["token_scores"]), "text_head": r["text"][:300]}, ensure_ascii=False, indent=2))
    try:
        m = httpx.get(client.base_url + "/metrics", timeout=10).text
        print("LOAD:", [l for l in m.splitlines() if l.startswith(("vllm:num_requests_running", "vllm:num_requests_waiting"))][:4])
    except Exception as e:
        print("LOAD: unavailable", type(e).__name__)

asyncio.run(main())
