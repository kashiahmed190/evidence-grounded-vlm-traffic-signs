"""
train_joint_lora.py

Trains ONE LoRA adapter on Qwen2-VL-2B-Instruct for ALL tasks in joint_train.jsonl
(occluder localization, visible-region localization, classification on full
images, classification on visible crops). The same adapter is then used to answer
RQ1-RQ5.

Same data pipeline and loss masking as train_qwen_grounding_lora.py (only the
ANSWER tokens contribute to the loss), plus:
  --seed     seeds python / numpy / torch and the DataLoader shuffle order
             (seeded, but GPU kernels are not guaranteed bit-exact)
  --limit    train on a random subset (for a quick smoke test)
  logging    train_config.json (all settings) and train_log.json (per-epoch loss
             and wall-clock seconds) are written next to the checkpoints

Usage:
    # smoke test (minutes):
    python train_joint_lora.py --limit 64 --epochs 1 --output-dir ../results/joint_smoketest
    # full run:
    nohup python -u train_joint_lora.py --seed 0 > ../logs/train_joint_seed0.txt 2>&1 &
"""

import os
os.environ["USE_TF"] = "0"

import json
import time
import random
import argparse

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model

# ============================================================
# CONFIG
# ============================================================
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
DEFAULT_TRAIN_JSONL = os.path.join(DATASET_ROOT, "joint_train.jsonl")
RESULTS_ROOT = os.environ.get("MLWA_RESULTS_ROOT", "results")

BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 8          # effective batch size = 16
LEARNING_RATE = 1e-4
MAX_LENGTH = 512
LOG_EVERY = 50

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Dataset / collate (identical logic to the grounding-only script)
# ============================================================
class TaskDataset(Dataset):
    def __init__(self, examples, dataset_root, processor):
        self.examples = examples
        self.dataset_root = dataset_root
        self.processor = processor

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        image = Image.open(os.path.join(self.dataset_root, ex["image_path"])).convert("RGB")

        prompt_messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": ex["question"]},
        ]}]
        prompt_text = self.processor.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True)
        full_text = prompt_text + ex["answer"] + self.processor.tokenizer.eos_token
        return {"image": image, "prompt_text": prompt_text, "full_text": full_text}


def make_collate_fn(processor):
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    def collate_fn(batch):
        input_ids_list, labels_list, attn_list = [], [], []
        pixel_values_list, grid_thw_list = [], []

        for item in batch:
            image = item["image"]
            prompt_inputs = processor(text=[item["prompt_text"]], images=[image], return_tensors="pt")
            prompt_len = prompt_inputs.input_ids.shape[1]

            full_inputs = processor(text=[item["full_text"]], images=[image], return_tensors="pt")
            input_ids = full_inputs.input_ids[0]
            if input_ids.shape[0] > MAX_LENGTH:
                input_ids = input_ids[:MAX_LENGTH]

            labels = input_ids.clone()
            labels[:prompt_len] = -100  # loss on the answer tokens only

            input_ids_list.append(input_ids)
            labels_list.append(labels)
            attn_list.append(torch.ones_like(input_ids))
            pixel_values_list.append(full_inputs.pixel_values)
            grid_thw_list.append(full_inputs.image_grid_thw)

        max_len = max(x.shape[0] for x in input_ids_list)

        def pad_1d(t, pad_value):
            if t.shape[0] == max_len:
                return t
            return torch.cat([t, torch.full((max_len - t.shape[0],), pad_value, dtype=t.dtype)], dim=0)

        return {
            "input_ids": torch.stack([pad_1d(x, pad_id) for x in input_ids_list]),
            "attention_mask": torch.stack([pad_1d(x, 0) for x in attn_list]),
            "labels": torch.stack([pad_1d(x, -100) for x in labels_list]),
            # Qwen2-VL takes flattened patches + a per-image grid, so images of
            # different sizes (the crops) are concatenated, not padded.
            "pixel_values": torch.cat(pixel_values_list, dim=0),
            "image_grid_thw": torch.cat(grid_thw_list, dim=0),
        }

    return collate_fn


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default=DEFAULT_TRAIN_JSONL)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="random subset size (smoke test)")
    args = ap.parse_args()

    output_dir = args.output_dir or os.path.join(RESULTS_ROOT, f"qwen2vl_joint_lora_seed{args.seed}")
    os.makedirs(output_dir, exist_ok=True)
    set_seed(args.seed)

    config = {**vars(args), "output_dir": output_dir, "model_id": MODEL_ID,
              "batch_size": BATCH_SIZE, "grad_accum_steps": GRAD_ACCUM_STEPS,
              "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS, "learning_rate": LEARNING_RATE,
              "max_length": MAX_LENGTH, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
              "lora_dropout": LORA_DROPOUT, "lora_target_modules": LORA_TARGET_MODULES}
    with open(os.path.join(output_dir, "train_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print("Config:", json.dumps(config, indent=2))

    examples = []
    with open(args.train_jsonl) as f:
        for line in f:
            examples.append(json.loads(line))
    if args.limit:
        examples = random.Random(args.seed).sample(examples, min(args.limit, len(examples)))
    print(f"Training examples: {len(examples)}")
    from collections import Counter
    print("By task:", dict(Counter(e["task"] for e in examples)))

    print("Loading processor and base model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype="auto", device_map="auto")
    model.config.use_cache = False

    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    dataset = TaskDataset(examples, DATASET_ROOT, processor)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            collate_fn=make_collate_fn(processor), num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed))

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE)
    print(f"Batches per epoch: {len(dataloader)} | planned optimizer steps: "
          f"{(len(dataloader) // GRAD_ACCUM_STEPS) * args.epochs}")

    model.train()
    global_step = 0
    log = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== Epoch {epoch}/{args.epochs} =====")
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss / GRAD_ACCUM_STEPS
            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM_STEPS

            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % LOG_EVERY == 0:
                    print(f"  step {global_step} | avg loss so far this epoch: {running_loss / (step + 1):.4f}")
            pbar.set_postfix(loss=f"{loss.item() * GRAD_ACCUM_STEPS:.4f}")

        epoch_loss = running_loss / len(dataloader)
        seconds = time.time() - t0
        print(f"Epoch {epoch} complete. Average loss: {epoch_loss:.4f} | {seconds / 60:.1f} min")
        log.append({"epoch": epoch, "avg_loss": epoch_loss, "seconds": seconds})

        epoch_dir = os.path.join(output_dir, f"epoch_{epoch}")
        model.save_pretrained(epoch_dir)
        processor.save_pretrained(epoch_dir)
        with open(os.path.join(output_dir, "train_log.json"), "w") as f:
            json.dump(log, f, indent=2)
        print(f"Saved checkpoint to {epoch_dir}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
