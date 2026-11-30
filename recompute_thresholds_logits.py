# vitstrain
# Filename: recompute_thresholds_logits.py
# Description: Recompute per-class optimal thresholds using raw logits instead of softmax probabilities.
#
# The thresholds stored in per_class_metrics.csv are optimised against softmax probabilities
# (scores in [0, 1]).  When a downstream system scores with raw logits the optimal cut-point
# is different; this script re-runs the same F1-maximisation sweep in logit space and writes
# per_class_metrics_logits.csv alongside the original file.
#
# Usage:
#   python recompute_thresholds_logits.py \
#       --model-dir  <path/to/saved-model>   \
#       --filter-data <path/to/prepared-dataset>
#
# Optional:
#   --split-json  <path/to/split.json>   (defaults to <filter-data>/split.json)
#   --steps       50                      (number of threshold candidates per class)
#   --output      per_class_metrics_logits.csv

import argparse
import csv
import logging
import sys
from pathlib import Path

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoImageProcessor, Trainer, TrainingArguments

# ---------------------------------------------------------------------------
# Allow imports from src/
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent / "src"))
from data_utils import collate_fn, load_prepared_dataset  # noqa: E402
from model_factory import load_model  # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)


def compute_per_class_metrics_logits(y_true, y_pred, logits, class_names, steps=50):
    """Same structure as fine_tune_vits.compute_per_class_metrics, but scores with raw logits.

    For each class the threshold search range is [min_logit, max_logit] for that class's
    column, sampled at `steps` evenly-spaced points.
    """
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = []

    for class_idx, class_name in enumerate(class_names):
        class_metrics = report[class_name]

        precision = float(class_metrics["precision"])
        recall    = float(class_metrics["recall"])
        f1        = float(class_metrics["f1-score"])
        support   = int(class_metrics["support"])

        y_true_binary  = (y_true == class_idx).astype(int)
        logit_scores   = logits[:, class_idx]

        lo, hi = float(logit_scores.min()), float(logit_scores.max())
        thresholds = np.linspace(lo, hi, steps)

        best_threshold    = float(np.median(thresholds))
        best_threshold_f1 = 0.0

        for threshold in thresholds:
            y_pred_binary = (logit_scores >= threshold).astype(int)
            threshold_f1  = f1_score(y_true_binary, y_pred_binary, zero_division=0)
            if threshold_f1 > best_threshold_f1:
                best_threshold_f1 = threshold_f1
                best_threshold    = threshold

        per_class_metrics.append({
            "class_name":       class_name,
            "class_id":         class_idx,
            "precision":        precision,
            "recall":           recall,
            "f1_score":         f1,
            "support":          support,
            "optimal_threshold": float(best_threshold),
            "threshold_f1":     float(best_threshold_f1),
        })

        logger.info(
            f"  {class_name}: logit threshold={best_threshold:.4f}, "
            f"F1={best_threshold_f1:.3f}, support={support}"
        )

    return per_class_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Recompute per-class optimal thresholds in logit space."
    )
    parser.add_argument("--model-dir",   required=True, help="Path to the saved model directory.")
    parser.add_argument("--filter-data", required=True, help="Path to the prepared dataset (imagefolder root).")
    parser.add_argument("--split-json",  default=None,  help="Path to split.json (default: <filter-data>/split.json).")
    parser.add_argument("--steps",       type=int, default=50, help="Number of threshold candidates per class.")
    parser.add_argument("--output",      default="per_class_metrics_logits.csv",
                        help="Output filename written inside --model-dir.")
    args = parser.parse_args()

    model_dir   = Path(args.model_dir)
    filter_data = Path(args.filter_data)
    split_json  = Path(args.split_json) if args.split_json else filter_data / "split.json"

    # ------------------------------------------------------------------
    # Load model & processor
    # ------------------------------------------------------------------
    logger.info(f"Loading model from {model_dir}")
    model     = load_model(logger, str(model_dir))
    processor = AutoImageProcessor.from_pretrained(str(model_dir), use_fast=True)

    id2label    = model.config.id2label
    class_names = [id2label[i] for i in sorted(id2label)]

    # ------------------------------------------------------------------
    # Load test split (reuse persisted split.json so IDs match training)
    # ------------------------------------------------------------------
    logger.info(f"Loading dataset from {filter_data}")
    ds_splits, _, _, image_mean, image_std = load_prepared_dataset(
        logger, filter_data, split_json_path=split_json
    )
    test_ds = ds_splits["test"]

    # Determine image size from processor
    crop_size = getattr(processor, "crop_size", None) or getattr(processor, "size", None)
    if isinstance(crop_size, dict):
        size = crop_size.get("height") or crop_size.get("shortest_edge", 224)
    elif isinstance(crop_size, int):
        size = crop_size
    else:
        size = 224

    _transforms = A.Compose([
        A.RandomResizedCrop(height=size, width=size, scale=(0.2, 1.0), p=1.0),
        A.Normalize(mean=image_mean, std=image_std),
        ToTensorV2(),
    ])

    def apply_transforms(examples):
        examples["pixel_values"] = [_transforms(image=np.array(i))["image"] for i in examples["image"]]
        return examples

    test_ds.set_transform(apply_transforms)

    # ------------------------------------------------------------------
    # Run inference with a minimal Trainer (no training, just predict)
    # ------------------------------------------------------------------
    predict_args = TrainingArguments(
        output_dir=str(model_dir / "_predict_tmp"),
        per_device_eval_batch_size=32,
        remove_unused_columns=False,
        dataloader_drop_last=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=predict_args,
        data_collator=collate_fn,
        processing_class=processor,
    )

    logger.info("Running predict on test split …")
    outputs = trainer.predict(test_ds)

    y_true  = outputs.label_ids
    logits  = outputs.predictions                     # raw logits, shape (N, C)
    y_pred  = logits.argmax(axis=1)

    # ------------------------------------------------------------------
    # Global metrics (for reference)
    # ------------------------------------------------------------------
    accuracy  = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="micro")
    recall    = recall_score(y_true, y_pred, average="micro")
    logger.info(f"Balanced accuracy={accuracy:.3f}  precision={precision:.3f}  recall={recall:.3f}")

    # ------------------------------------------------------------------
    # Per-class metrics with logit thresholds
    # ------------------------------------------------------------------
    logger.info(f"Sweeping logit thresholds ({args.steps} steps per class) …")
    per_class = compute_per_class_metrics_logits(y_true, y_pred, logits, class_names, steps=args.steps)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out_path = model_dir / args.output
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)

    logger.info(f"Logit-based per-class metrics saved to {out_path}")


if __name__ == "__main__":
    main()
