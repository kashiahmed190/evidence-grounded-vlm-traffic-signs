# Evidence-grounded evaluation of vision-language models for partially visible traffic signs

Code for the paper *"Evidence-Grounded Evaluation of Vision-Language Models for Partially Visible Traffic Signs"*.
One joint LoRA adapter on Qwen2-VL-2B-Instruct is trained for four tasks (occluder localisation, visible-region
localisation, full-image classification, visible-crop classification) and evaluated under controlled evidence
conditions (full image, ground-truth crop, predicted crop, occluder masked, foliage only, blank).

This repository contains only the code used for the paper's results. The images, adapters and result files are not included.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Data preparation, training, evaluation and seed aggregation (the main pipeline) |
| `verification/` | Re-runs every evaluation from the saved adapters and checks each number in the paper against the regenerated tables |
| `baselines/` | Zero-shot Qwen2-VL, classification-only LoRA, ResNet-50 and ViT-B/16 baselines |
| `intervention/` | Counterfactual controls (predicted vs random crop, masked predicted vs masked random box) |
| `figures/` | Scripts for the result figures and the qualitative figure; `tikz/` has the TikZ diagrams |
| `data/fixed_split.json` | Train/test split by sign (all 9 occlusion levels of a sign stay on one side); reused unchanged from the earlier study |

## Setup

```bash
pip install -r requirements.txt        # GPU with about 24 GB or more recommended (we used an NVIDIA A40, 48 GB)
export MLWA_DATASET_ROOT=/path/to/dataset     # contains actual/, occluded/<level>/<class>/, occ_masks/, fixed_split.json
export MLWA_RESULTS_ROOT=/path/to/results     # adapters and result files are written here
```

The dataset (four classes: crosswalk, speedlimit, stop, trafficlight; synthetic occlusion at 10-80%) comes from the earlier
study; add its link here. The split in `data/fixed_split.json` should be copied into the dataset folder.

## Pipeline (run from `src/`)

```bash
# 1. Region labels from the occlusion masks, then merge with the split and class labels
python extract_region_labels.py
python consolidate_metadata.py
python extract_visible_crops.py

# 2. Training data
python build_grounding_training_data.py
python build_joint_training_data.py          # writes joint_train.jsonl (the four tasks)

# 3. Train one joint adapter per seed (3 epochs, LoRA r=16, alpha=32)
for S in 0 1 2; do python train_joint_lora.py --seed $S; done

# 4. Evaluate seed 0 (for seeds 1 and 2 change the adapter directory and tag; see verification/verify_reproduce.sh for the exact calls)
python eval_grounding.py --adapter-dir $MLWA_RESULTS_ROOT/qwen2vl_joint_lora_seed0/epoch_3 --tag _joint   # RQ1, RQ2 (localisation)
python eval_rq3_rq4_rq5.py                   # RQ3-RQ5 (classification under controlled evidence)
python eval_prompt_robustness.py             # eight alternative classification prompts
python grounding_baseline_checks.py          # trivial-box baselines
python colour_baseline_rq5.py                # colour-only baselines
python aggregate_seeds.py                    # mean and SD over seeds
```

## Reproducing the paper's numbers

```bash
TEX=/path/to/main.tex ORIG=$MLWA_RESULTS_ROOT bash verification/verify_reproduce.sh
```

This writes `provenance.json` (SHA-256 of each adapter), re-runs inference from the saved adapters into `outputs/fresh_results`,
compares the raw outputs with the original ones, regenerates every table and checks each number in the paper
(`python verification/make_tables.py --results-dir DIR --tex main.tex --out OUT` does the table check alone).
`LIMIT=64` runs a quick pipeline test on a subset.

## Baselines and controls

```bash
nohup bash baselines/run_all_unattended.sh > outputs/baselines_master.log 2>&1 &   # train and evaluate all baselines, then build tables
bash intervention/run_intervention.sh                                                # counterfactual controls
python figures/make_figures.py --results-dir results --out outputs/figures_out       # result figures
python figures/make_qualitative.py --dataset dataset --results results --out outputs/figures_out
```

Common options for the shell scripts: `ROOT`, `DATASET`, `ORIG` (original results), `CODE_DIR` (default `src/`), `SEEDS`, `RESUME=1`, `LIMIT=N`, `PYTHON`.

## Notes

- Seeds fix Python, NumPy, PyTorch and data order, but GPU kernels are not guaranteed bit-exact. The verification step reproduces the saved outputs by re-running inference from the saved adapters, not by retraining.
- Script defaults read `MLWA_DATASET_ROOT` and `MLWA_RESULTS_ROOT`; most scripts also accept explicit path arguments.

## Citation

Add the BibTeX entry once the paper is published.
