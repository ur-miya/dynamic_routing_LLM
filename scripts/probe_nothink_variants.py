import asyncio, json, os, sys, tempfile
from pathlib import Path
import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from src.models.teacher_client import TeacherClient

cfg = dict(yaml.safe_load(Path("configs/models.yaml").read_text())["teacher"]); cfg["max_retries"] = 1
os.environ.update({k: v for k, v in dotenv_values(".env.teacher_standin").items() if v is not None})
tmp = str(Path(tempfile.mkdtemp()) / "v.sqlite3")
PROMPTS = ["Объясни в трёх предложениях, чем отличается TCP от UDP.",
           "Сколько будет 17 * 23? Ответь кратко.",
           "Напиши функцию на Python, которая проверяет, является ли строка палиндромом."]


class Prefill(TeacherClient):
    def render(self, messages, add_generation_prompt=True):
        s = super().render(messages, add_generation_prompt)
        return s + "<think>\n\n</think>\n\n" if add_generation_prompt else s


async def run(client, name):
    rows = []
    for q in PROMPTS:
        r = await client.generate_one([{"role": "user", "content": q}], 512, 0.0, 1.0, 0, 1, None)
        ct = (r["usage"] or {}).get("completion_tokens") or 0
        rows.append({"variant": name, "latency_ms": round(r["latency_ms"]), "completion_tokens": ct,
                     "ms_per_tok": round(r["latency_ms"] / ct, 1) if ct else None, "finish": r["finish_reason"],
                     "think": "<think" in r["text"], "head": r["text"][:110].replace("\n", "\\n")})
    return rows


async def main():
    out = []
    for name, cls, nt in [("soft_switch_only", TeacherClient, True), ("prefill_empty_think", Prefill, False),
                          ("prefill+soft_switch", Prefill, True)]:
        c = dict(cfg); c["no_think"] = nt
        out += await run(cls(c, env_file=None, cache_path=tmp), name)
    for r in out:
        print(json.dumps(r, ensure_ascii=False))

asyncio.run(main())
