#!/usr/bin/env python3
"""Baseline B: conventional ImageNet-pretrained classifiers (ResNet-50, ViT-B/16) fine-tuned on the SAME
classification training examples as the VLM (full images + ground-truth visible crops of the 995 training
signs), last epoch (no validation / early stopping), then scored by the SAME run_eval pipeline:
full, GT crop, predicted crop (joint-VLM boxes), occluder-masked, foliage-only, blank controls.

  python train_cnn_baseline.py --code-dir src --hf-model microsoft/resnet-50 --name resnet50 --seed 0 ...
  python train_cnn_baseline.py ... --hf-model google/vit-base-patch16-224 --name vitb16 --seed 0
"""
import argparse, json, os, random, sys, time
import numpy as np, torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--hf-model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--boxes-from", required=True)
ap.add_argument("--train-jsonl", default=os.path.join(os.environ.get("MLWA_DATASET_ROOT", "dataset"), "joint_train.jsonl"))
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, a.code_dir)
import eval_rq3_rq4_rq5 as ev
from baselines_common import CATS, vlm_box_strings, with_fixed_boxes, test_records

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
dev = "cuda"
proc = AutoImageProcessor.from_pretrained(a.hf_model)
mean = torch.tensor(proc.image_mean).view(3, 1, 1); std = torch.tensor(proc.image_std).view(3, 1, 1)
SIZE = 224


def to_tensor(img):
    img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    return (x - mean) / std


class DS(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        return to_tensor(Image.open(os.path.join(ev.DATASET_ROOT, r["image_path"]))), CATS.index(r["answer"])


rows = [json.loads(l) for l in open(a.train_jsonl)]
rows = [r for r in rows if r["task"] in ("classify_full", "classify_gt_visible_crop")]
assert all(r["split"] == "train" for r in rows)
if a.limit:
    rows = random.Random(a.seed).sample(rows, a.limit)
print(f"{a.name} seed {a.seed}: {len(rows)} training examples")
dl = DataLoader(DS(rows), batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True,
                generator=torch.Generator().manual_seed(a.seed))
model = AutoModelForImageClassification.from_pretrained(a.hf_model, num_labels=len(CATS),
                                                        ignore_mismatched_sizes=True).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
total = a.epochs * len(dl)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / total))
log, t0 = [], time.time()
for ep in range(a.epochs):
    model.train(); tot, n = 0.0, 0
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(pixel_values=x).logits.float(), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        tot += loss.item() * len(y); n += len(y)
    log.append({"epoch": ep + 1, "loss": tot / n, "elapsed_s": time.time() - t0})
    print(log[-1])
os.makedirs(a.out_dir, exist_ok=True)
tag = f"_{a.name}_seed{a.seed}"
json.dump({"args": vars(a), "log": log, "train_hours": (time.time() - t0) / 3600},
          open(os.path.join(a.out_dir, f"train_log{tag}.json"), "w"), indent=2)
torch.save(model.state_dict(), os.path.join(a.out_dir, f"{a.name}_seed{a.seed}.pt"))

model.eval()


@torch.no_grad()
def cnn_generate(images, question, max_new_tokens, desc=""):
    out = []
    for s in range(0, len(images), 128):
        x = torch.stack([to_tensor(i) for i in images[s:s + 128]]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out += [CATS[k] for k in model(pixel_values=x).logits.argmax(-1).tolist()]
    return out


recs = test_records(ev.DATASET_ROOT)
if a.limit:
    recs = recs[:a.limit]
gen = with_fixed_boxes(cnn_generate, vlm_box_strings(a.boxes_from, recs), ev.Q_VISIBLE)
ev.run_eval(recs, ev.DATASET_ROOT, gen, a.out_dir, B=1000, tag=tag, make_fig=False)
