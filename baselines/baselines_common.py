"""Shared helpers for the baseline experiments. Everything is scored by the SAME pipeline
(eval_rq3_rq4_rq5.run_eval) as the joint VLM, so only the classifier changes."""
import json, os, re

CATS = ["crosswalk", "speedlimit", "stop", "trafficlight"]
_KEYS = [("crosswalk", [r"cross\s?walk", r"crossing", r"pedestrian"]),
         ("speedlimit", [r"speed"]),
         ("stop", [r"\bstop\b(?!\s?light)"]),
         ("trafficlight", [r"traffic\s?light", r"traffic\s?signal", r"stop\s?light"])]


def keyword_parse(text):
    """LENIENT parser for the zero-shot model, which answers in sentences ('This is a stop sign.').
    Returns a class name when exactly one class is named, otherwise 'invalid'."""
    t = text.split("<|im_end|>")[0].replace("<|endoftext|>", "").strip().lower()
    hits = [c for c, pats in _KEYS if any(re.search(p, t) for p in pats)]
    return hits[0] if len(hits) == 1 else "invalid"


def vlm_box_strings(per_image_jsonl, records):
    """Predicted visible-region boxes of the joint VLM, as Qwen box strings, in `records` order.
    Used for the 'predicted crop' condition of every baseline (so only the classifier differs)."""
    boxes = {}
    with open(per_image_jsonl) as f:
        for line in f:
            r = json.loads(line)
            boxes[r["image_path"]] = r.get("pred_box")
    out = []
    for rec in records:
        b = boxes.get(rec["image_path"])
        out.append("" if not b else f"<|box_start|>({b[0]},{b[1]}),({b[2]},{b[3]})<|box_end|>")
    return out


def with_fixed_boxes(generate_fn, vis_raw, q_visible):
    """Answer the 'locate visible region' stage from the supplied boxes; delegate everything else."""
    def g(images, question, max_new_tokens, desc=""):
        if question == q_visible:
            assert len(images) == len(vis_raw), (len(images), len(vis_raw))
            return list(vis_raw)
        return generate_fn(images, question, max_new_tokens, desc)
    return g


def test_records(dataset_root):
    recs = json.load(open(os.path.join(dataset_root, "consolidated_metadata.json")))
    return [r for r in recs if r["split"] == "test"]
