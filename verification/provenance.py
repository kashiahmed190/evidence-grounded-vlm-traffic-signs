#!/usr/bin/env python3
"""Record exactly which model, adapters, data and software produced the fresh results."""
import argparse, glob, hashlib, json, os, platform, subprocess, sys, datetime

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True, help="results (original, with adapters)")
ap.add_argument("--dataset", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def sha(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


prov = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "host": platform.node(),
        "python": sys.version.split()[0], "base_model": "Qwen/Qwen2-VL-2B-Instruct"}
for pkg in ("torch", "transformers", "peft", "numpy", "accelerate", "pillow"):
    try:
        prov[pkg] = __import__("importlib.metadata", fromlist=["version"]).version(pkg)
    except Exception:
        prov[pkg] = None
try:
    prov["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                           "--format=csv,noheader"], text=True).strip()
except Exception:
    prov["gpu"] = None

meta_path = os.path.join(a.dataset, "consolidated_metadata.json")
recs = json.load(open(meta_path))
prov["dataset"] = {"metadata_sha256": sha(meta_path), "n_images": len(recs),
                   "n_train": sum(r["split"] == "train" for r in recs),
                   "n_test": sum(r["split"] == "test" for r in recs),
                   "n_base_images_train": len({r["base_image_id"] for r in recs if r["split"] == "train"}),
                   "n_base_images_test": len({r["base_image_id"] for r in recs if r["split"] == "test"}),
                   "classes": sorted({r["category"] for r in recs}),
                   "levels": sorted({str(r["occlusion_level"]) for r in recs})}

prov["adapters"] = {}
for s in (0, 1, 2):
    d = os.path.join(a.results, f"qwen2vl_joint_lora_seed{s}")
    ent = {}
    for f in glob.glob(os.path.join(d, "epoch_3", "*")):
        if os.path.isfile(f) and (f.endswith(".safetensors") or f.endswith(".json") or f.endswith(".bin")):
            ent[os.path.basename(f)] = {"bytes": os.path.getsize(f), "sha256": sha(f)}
    for f in ("train_config.json", "train_log.json"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            ent[f] = {"bytes": os.path.getsize(p), "sha256": sha(p)}
            if f == "train_config.json":
                ent["train_config"] = json.load(open(p))
    prov["adapters"][f"seed{s}"] = ent
json.dump(prov, open(a.out, "w"), indent=2)
print(json.dumps({k: v for k, v in prov.items() if k != "adapters"}, indent=2))
for s, e in prov["adapters"].items():
    print(s, {k: v["sha256"][:12] for k, v in e.items() if isinstance(v, dict) and "sha256" in v})
