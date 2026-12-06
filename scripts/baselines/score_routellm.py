import hashlib, json, os, sys, time
from pathlib import Path
os.environ["HF_HOME"] = os.path.expanduser("~/envs/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("OPENAI_API_KEY", "unused-bert-router-only")
import importlib.metadata as md
import numpy as np, pyarrow.parquet as pq, torch
from routellm.routers.routers import BERTRouter

ROOT = Path.cwd()
SNAP = "86237e3df400762178ea98379477b8296e66d5e4"
CKPT = Path(os.path.expanduser(f"~/envs/hf_cache/hub/models--routellm--bert_gpt4_augmented/snapshots/{SNAP}"))
BASE = ROOT / "artifacts/baselines/routellm"
OUT = BASE / time.strftime("run_%Y%m%dT%H%M%SZ", time.gmtime())
OUT.mkdir(parents=True)
torch.set_num_threads(min(16, os.cpu_count() or 1))

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

router = BERTRouter(str(CKPT)); router.model.eval()
tok, model = router.tokenizer, router.model

def scores(texts, bs=16):
    order = np.argsort([len(t) for t in texts]); res = np.empty(len(texts)); t0 = time.time()
    for k, i in enumerate(range(0, len(texts), bs)):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits.double(), dim=-1)
        res[idx] = (1 - p[:, -2:].sum(dim=1)).numpy()
        if k % 20 == 0:
            print(f"{i + len(idx)}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    return res

manifest = {"routellm": md.version("routellm"), "torch": torch.__version__, "checkpoint": "routellm/bert_gpt4_augmented",
            "snapshot": SNAP, "input_column": "prompt (history not used)", "inputs": {}, "outputs": {}}
for split in ["val", "test"]:
    src = ROOT / f"data/generations/{split}_generations.parquet"
    t = pq.read_table(src, columns=["pair_id", "prompt"]).to_pandas()
    texts = t["prompt"].fillna("").astype(str).tolist()
    if split == "val":
        ref = [router.calculate_strong_win_rate(x) for x in texts[:20]]
        diff = float(np.max(np.abs(np.array(ref) - scores(texts[:20]))))
        print("max |batched - original| on 20 prompts:", diff, flush=True)
        manifest["parity_check_max_abs_diff"] = diff
    t["strong_win_rate"] = scores(texts)
    dst = OUT / f"{split}_strong_win_rate.parquet"
    t[["pair_id", "strong_win_rate"]].to_parquet(dst, index=False)
    manifest["inputs"][split] = {"path": str(src), "sha256": sha(src), "rows": len(t)}
    manifest["outputs"][split] = {"path": str(dst), "sha256": sha(dst), "rows": len(t)}
manifest["script_sha256"] = sha(__file__)
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
(BASE / "latest_run.txt").write_text(str(OUT) + "\n")
print("ROUTELLM_SCORED", OUT)
