#!/usr/bin/env python
"""
Export a model trained with vitstrain (src/fine_tune_vits.py) to a Hugging Face model repo
with a generated model card. Defaults to the MBARI-org organization.

What gets uploaded (whatever exists in the model directory):
  config.json, model.safetensors, preprocessor_config.json   -> transformers weights
  model.onnx (+ external data)                               -> ONNX export (--export-onnx)
  eval_results.json, all_results.json, per_class_metrics.csv,
  optimal_thresholds_*.csv (latest), training_args.json      -> metrics / provenance
  confusion_matrix_*.png, pr_curves_*.png, loss_curve_*.png  -> images/
  loss_history_<model>.json (model dir or its parent)        -> training curves
  README.md                                                  -> generated model card

Models whose backbone has no transformers classification head (e.g. DINOv3) are saved by
vitstrain with a small wrapper class. For those, this script writes a self-contained
modeling_vitstrain.py and an auto_map entry in config.json, so the Hub repo loads with
AutoModelForImageClassification.from_pretrained(..., trust_remote_code=True) without vitstrain.

Checkpoints, optimizer state and the pickled training_args.bin are never uploaded.

Usage:
  huggingface-cli login            # or export HF_TOKEN=...
  python export_to_hf.py /mnt/DeepSea-AI/models/i2MAP/mbari-i2map-dinov3-20260929 --dry-run
  python export_to_hf.py /mnt/DeepSea-AI/models/i2MAP/mbari-i2map-dinov3-20260929 --private \
      --base-model facebook/dinov3-vitl16-pretrain-lvd1689m \
      --dataset-description "i2MAP midwater ROV crops, VARS-verified labels"

--base-model is needed for models saved with transformers >= 4.5x, which no longer write
config._name_or_path; older outputs (e.g. the catsdogs examples) have it and it is inferred.

Requires: huggingface_hub, transformers (torch only for converting training_args.bin).
"""

import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

DEFAULT_ORG = "MBARI-org"
DINOV3_LICENSE_LINK = "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"

# Files copied verbatim from the model directory if present.
CORE_FILES = ["config.json", "model.safetensors", "preprocessor_config.json"]
METRIC_FILES = ["eval_results.json", "all_results.json", "per_class_metrics.csv"]
PLOT_PREFIXES = {"confusion_matrix": "Confusion matrix", "pr_curves": "Precision-recall curves", "loss_curve": "Loss curves"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir", type=Path, help="Output directory written by fine_tune_vits.py")
    p.add_argument("--repo-id", help=f"Hub repo id (default: {DEFAULT_ORG}/<model_dir name>)")
    p.add_argument("--org", default=DEFAULT_ORG, help="Hub organization used when --repo-id is not given")
    p.add_argument("--private", action="store_true", help="Create the repo as private")
    p.add_argument("--base-model", help="Hub id of the base model; inferred from config.json if omitted. 'none' to omit")
    p.add_argument("--license", help="License id (default: dinov3 license for DINOv3 bases, else apache-2.0)")
    p.add_argument("--title", help="Card title (default: repo name)")
    p.add_argument("--description", default="", help="Short description paragraph for the card")
    p.add_argument("--dataset-description", default="", help="Training data description for the card")
    p.add_argument("--extra-card-md", type=Path, help="Markdown file appended to the card (intended use, caveats, ...)")
    p.add_argument("--tags", nargs="*", default=[], help="Extra Hub tags")
    p.add_argument("--no-onnx", action="store_true", help="Do not upload model.onnx even if present")
    p.add_argument("--loss-history", type=Path, help="Path to loss_history_<model>.json if not next to the model")
    p.add_argument("--staging-dir", type=Path, help="Build the repo here instead of a temp dir (kept afterwards)")
    p.add_argument("--dry-run", action="store_true", help="Build the repo folder and card but do not upload")
    p.add_argument("--commit-message", default="Upload model exported from vitstrain")
    p.add_argument("--token", help="HF token (default: HF_TOKEN env or cached login)")
    return p.parse_args()


# ----------------------------------------------------------------------------- helpers


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def read_csv(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def latest(paths):
    paths = sorted(paths, key=lambda p: p.stat().st_mtime)
    return paths[-1] if paths else None


def fmt(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else f"{f:.3f}"


def md_table(rows, columns=None):
    if not rows:
        return ""
    columns = columns or list(rows[0])
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    out += ["| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(out)


def infer_base_model(config):
    """Turn config._name_or_path (often a local path) into an 'org/name' Hub id guess."""
    name = config.get("_name_or_path") or ""
    if not name:
        return None
    parts = [p for p in Path(name.rstrip("/")).parts if p not in ("/", "")]
    return "/".join(parts[-2:]) if len(parts) >= 2 else None


def is_wrapper_model(config):
    """vitstrain's BackboneClassifier stores classifier_input_size; native heads do not."""
    return "classifier_input_size" in config


def image_size(preproc):
    for key in ("crop_size", "size"):
        v = preproc.get(key)
        if isinstance(v, int):
            return v
        if isinstance(v, dict):
            for k in ("height", "shortest_edge", "width"):
                if k in v:
                    return int(v[k])
    return 224


# ----------------------------------------------------------------------------- remote code

MODELING_TEMPLATE = '''"""
Classification wrapper used by vitstrain (https://github.com/mbari-org/vitstrain) for backbones
that transformers ships without an image-classification head. Generated by export_to_hf.py.

Load with:
    AutoModelForImageClassification.from_pretrained(repo_id, trust_remote_code=True)
"""
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import ImageClassifierOutput
from {module} import {backbone_cls}, {base_cls}


def extract_features(outputs):
    if getattr(outputs, "pooler_output", None) is not None:
        return outputs.pooler_output
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is not None:
        if hidden.ndim == 3:
            return hidden[:, 0]
        if hidden.ndim == 4:
            return hidden.mean(dim=(-2, -1))
    raise RuntimeError(f"Unsupported output type: {{type(outputs)}}")


class {cls_name}({base_cls}):
    base_model_prefix = "{prefix}"

    def __init__(self, config):
        super().__init__(config)
        setattr(self, "{prefix}", {backbone_cls}(config))
        self.dropout = nn.Dropout(getattr(config, "classifier_dropout", 0.1))
        self.classifier = nn.Linear(config.classifier_input_size, config.num_labels)
        self.post_init()

    def forward(self, pixel_values, labels=None, **kwargs):
        outputs = getattr(self, "{prefix}")(pixel_values=pixel_values)
        logits = self.classifier(self.dropout(extract_features(outputs)))
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return ImageClassifierOutput(loss=loss, logits=logits)
'''


def write_remote_code(stage, config):
    """Write modeling_vitstrain.py and point config.json's auto_map at it."""
    from transformers import CONFIG_MAPPING, MODEL_MAPPING, PreTrainedModel

    config_cls = CONFIG_MAPPING[config["model_type"]]
    backbone_cls = MODEL_MAPPING[config_cls]
    base_cls = next(c for c in backbone_cls.__mro__[1:] if issubclass(c, PreTrainedModel))
    cls_name = (config.get("architectures") or [None])[0] or re.sub(r"Model$", "", backbone_cls.__name__) + "ForImageClassification"

    code = MODELING_TEMPLATE.format(
        module=backbone_cls.__module__,
        backbone_cls=backbone_cls.__name__,
        base_cls=base_cls.__name__,
        cls_name=cls_name,
        prefix=backbone_cls.base_model_prefix,
    )
    (stage / "modeling_vitstrain.py").write_text(code)

    config["architectures"] = [cls_name]
    config["auto_map"] = {"AutoModelForImageClassification": f"modeling_vitstrain.{cls_name}"}
    (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return cls_name


def convert_training_args(src, dst):
    """training_args.bin is a pickle; store a readable JSON copy instead."""
    try:
        import torch

        args = torch.load(src, weights_only=False)
        d = args.to_dict() if hasattr(args, "to_dict") else vars(args)
        dst.write_text(json.dumps(d, indent=2, default=str) + "\n")
        return d
    except Exception as e:  # noqa: BLE001 - optional provenance only
        print(f"  ! could not convert training_args.bin ({e}); skipping")
        return {}


# ----------------------------------------------------------------------------- card


def build_card(a, repo_id, config, preproc, stage, files, train_args, wrapper_cls):
    labels = config.get("id2label", {})
    labels = [labels[k] for k in sorted(labels, key=lambda k: int(k))]
    eval_res = read_json(stage / "eval_results.json")
    pcm = read_csv(stage / "per_class_metrics.csv")
    size = image_size(preproc)
    base = a.base_model
    is_dinov3 = "dinov3" in (base or config.get("_name_or_path", "") or config.get("model_type", "")).lower()

    # --- metadata
    meta = ["---", "library_name: transformers", "pipeline_tag: image-classification"]
    lic = a.license or ("other" if is_dinov3 else "apache-2.0")
    meta.append(f"license: {lic}")
    if lic == "other" and is_dinov3:
        meta += ["license_name: dinov3-license", f"license_link: {DINOV3_LICENSE_LINK}"]
    if base:
        meta.append(f"base_model: {base}")
    tags = ["vitstrain", "mbari", "marine-biology", "ocean", config.get("model_type", "")]
    tags += ["onnx"] if "model.onnx" in files else []
    tags += a.tags
    meta.append("tags:")
    meta += [f"- {t}" for t in dict.fromkeys(t for t in tags if t)]

    metrics = []
    if "eval_accuracy" in eval_res:
        metrics.append(("accuracy", "Accuracy", eval_res["eval_accuracy"]))
    if pcm and "recall" in pcm[0]:
        metrics.append(("accuracy", "Balanced accuracy", sum(float(r["recall"]) for r in pcm) / len(pcm)))
    if pcm and "f1_score" in pcm[0]:
        metrics.append(("f1", "Macro F1", sum(float(r["f1_score"]) for r in pcm) / len(pcm)))
    if metrics:
        meta += ["model-index:", f"- name: {repo_id.split('/')[-1]}", "  results:", "  - task:",
                 "      type: image-classification", "      name: Image Classification",
                 "    dataset:", "      type: imagefolder", "      name: held-out validation split",
                 "    metrics:"]
        for t, n, v in metrics:
            meta += [f"    - type: {t}", f"      name: {n}", f"      value: {float(v):.4f}"]
    meta.append("---")

    # --- body
    title = a.title or repo_id.split("/")[-1]
    body = [f"# {title}", ""]
    body.append(a.description or f"Image classifier from [MBARI](https://www.mbari.org) "
                f"fine-tuned with [vitstrain](https://github.com/mbari-org/vitstrain)"
                + (f" from [`{base}`](https://huggingface.co/{base})." if base else "."))
    body += ["", "## Model details", "",
             "| | |", "|---|---|",
             f"| Architecture | `{(config.get('architectures') or ['?'])[0]}` (`{config.get('model_type', '?')}`) |",
             f"| Base model | {f'`{base}`' if base else 'n/a'} |",
             f"| Input size | {size} x {size} RGB |",
             f"| Classes | {len(labels)} |",
             f"| Normalization mean | `{[round(x, 4) for x in preproc.get('image_mean', [])]}` |",
             f"| Normalization std | `{[round(x, 4) for x in preproc.get('image_std', [])]}` |"]
    if train_args:
        for k, n in [("num_train_epochs", "Max epochs"), ("learning_rate", "Learning rate"),
                     ("per_device_train_batch_size", "Batch size / device")]:
            if k in train_args:
                body.append(f"| {n} | {train_args[k]} |")
    if "epoch" in eval_res:
        body.append(f"| Best epoch | {fmt(eval_res['epoch'])} |")
    body += ["", "Normalization statistics are computed from the training data, not ImageNet; "
             "use the included `preprocessor_config.json`."]

    if a.dataset_description:
        body += ["", "## Training data", "", a.dataset_description]

    body += ["", "## Labels", "", ", ".join(f"`{l}`" for l in labels)]

    if metrics or pcm:
        body += ["", "## Evaluation", "", "Metrics on the held-out validation split produced during training.", ""]
        body += [f"- **{n}:** {float(v):.4f}" for _, n, v in metrics]
        if pcm:
            body += ["", "### Per-class metrics", "", md_table(pcm)]
        if any(f.startswith("optimal_thresholds") for f in files):
            body += ["", "Per-class optimal score thresholds (max F1) are in `optimal_thresholds.csv`."]
    for img in sorted(f for f in files if f.startswith("images/")):
        label = next((v for k, v in PLOT_PREFIXES.items() if Path(img).name.startswith(k)), Path(img).stem)
        body += ["", f"### {label}", "", f"![{label}]({img})"]

    # --- usage
    trc = ", trust_remote_code=True" if wrapper_cls else ""
    body += ["", "## Usage", "", "### transformers", "", "```python",
             "import torch",
             "from PIL import Image",
             "from transformers import AutoImageProcessor, AutoModelForImageClassification", "",
             f'repo = "{repo_id}"',
             "processor = AutoImageProcessor.from_pretrained(repo)",
             f"model = AutoModelForImageClassification.from_pretrained(repo{trc}).eval()", "",
             'image = Image.open("crop.jpg").convert("RGB")',
             "with torch.no_grad():",
             "    probs = model(**processor(images=image, return_tensors=\"pt\")).logits.softmax(-1)[0]",
             "top = probs.topk(min(3, len(probs)))",
             "for p, i in zip(top.values, top.indices):",
             '    print(f"{model.config.id2label[i.item()]}: {p:.3f}")',
             "```"]
    if wrapper_cls:
        body += ["", f"`{config.get('model_type')}` has no built-in classification head in transformers, so this "
                 "repo includes `modeling_vitstrain.py` (a linear head on the CLS / pooled embedding). "
                 "`trust_remote_code=True` loads it."]
    if "model.onnx" in files:
        body += ["", "### ONNX", "", "Input `pixel_values` (N x 3 x {0} x {0}, float32, normalized), output `logits`.".format(size),
                 "", "```python",
                 "import numpy as np, onnxruntime as ort",
                 "from huggingface_hub import snapshot_download",
                 "from PIL import Image",
                 "from transformers import AutoImageProcessor", "",
                 f'repo = "{repo_id}"',
                 'local = snapshot_download(repo, allow_patterns=["model.onnx*", "*.json"])',
                 'session = ort.InferenceSession(f"{local}/model.onnx")',
                 "processor = AutoImageProcessor.from_pretrained(repo)",
                 'x = processor(images=Image.open("crop.jpg").convert("RGB"), return_tensors="pt")["pixel_values"]',
                 'logits = session.run(None, {"pixel_values": x.numpy().astype(np.float32)})[0]',
                 "```"]

    if a.extra_card_md:
        body += ["", a.extra_card_md.read_text().strip()]

    body += ["", "## Citation / contact", "",
             "Monterey Bay Aquarium Research Institute (MBARI). Trained with "
             "[mbari-org/vitstrain](https://github.com/mbari-org/vitstrain)."]
    return "\n".join(meta) + "\n\n" + "\n".join(body) + "\n"


# ----------------------------------------------------------------------------- main


def stage_repo(a, stage):
    src = a.model_dir
    missing = [f for f in CORE_FILES if not (src / f).exists()]
    if missing:
        sys.exit(f"{src} is missing {missing}; is this a fine_tune_vits.py output directory?")

    files = []

    def put(path, name=None):
        name = name or path.name
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, stage / name)
        files.append(name)
        print(f"  + {name}")

    for f in CORE_FILES + METRIC_FILES:
        if (src / f).exists():
            put(src / f)

    if not a.no_onnx:
        for f in sorted(src.glob("model.onnx*")):  # includes external-data files for >2 GB graphs
            put(f)

    thr = latest(list(src.glob("optimal_thresholds_*.csv")))
    if thr:
        put(thr, "optimal_thresholds.csv")

    for prefix in PLOT_PREFIXES:
        png = latest(list(src.glob(f"{prefix}_*.png")))
        if png:
            put(png, f"images/{prefix}.png")

    lh = a.loss_history or next((p for p in [src / f"loss_history_{src.name}.json",
                                             src.parent / f"loss_history_{src.name}.json"] if p.exists()), None)
    if lh and lh.exists():
        put(lh, "loss_history.json")

    train_args = {}
    if (src / "training_args.bin").exists():
        train_args = convert_training_args(src / "training_args.bin", stage / "training_args.json")
        if train_args:
            files.append("training_args.json")
            print("  + training_args.json (converted from training_args.bin)")

    return files, train_args


def resolve_base_model(a, config, api):
    if a.base_model and a.base_model.lower() == "none":
        return None
    if a.base_model:
        return a.base_model
    guess = infer_base_model(config)
    if not guess:
        print("  ! could not infer base model; pass --base-model org/name")
        return None
    if api is not None:
        try:
            api.model_info(guess)
        except Exception:  # noqa: BLE001
            print(f"  ! inferred base model '{guess}' not found on the Hub; omitting (use --base-model)")
            return None
    print(f"  base model: {guess} (inferred from config._name_or_path)")
    return guess


def main():
    a = parse_args()
    a.model_dir = a.model_dir.expanduser().resolve()
    repo_id = a.repo_id or f"{a.org}/{a.model_dir.name}"

    api = None
    if not a.dry_run:
        from huggingface_hub import HfApi

        api = HfApi(token=a.token)
        try:
            print(f"Logged in to the Hub as {api.whoami()['name']}")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Not authenticated with the Hub ({e}). Run `huggingface-cli login` or set HF_TOKEN.")

    tmp = None
    if a.staging_dir:
        stage = a.staging_dir.expanduser().resolve()
        if stage.exists() and any(stage.iterdir()):
            sys.exit(f"Staging dir {stage} is not empty")
        stage.mkdir(parents=True, exist_ok=True)
    else:
        tmp = tempfile.TemporaryDirectory(prefix="hf-export-")
        stage = Path(tmp.name)

    print(f"Staging {a.model_dir} -> {stage}")
    files, train_args = stage_repo(a, stage)

    config = read_json(stage / "config.json")
    preproc = read_json(stage / "preprocessor_config.json")
    a.base_model = resolve_base_model(a, config, api)

    wrapper_cls = None
    if is_wrapper_model(config):
        wrapper_cls = write_remote_code(stage, config)
        files.append("modeling_vitstrain.py")
        print(f"  + modeling_vitstrain.py ({wrapper_cls}, loaded via trust_remote_code)")

    card = build_card(a, repo_id, config, preproc, stage, files, train_args, wrapper_cls)
    (stage / "README.md").write_text(card)
    print("  + README.md")

    if a.dry_run:
        if tmp:  # keep the result so it can be inspected
            keep = Path.cwd() / f"hf-export-{a.model_dir.name}"
            shutil.copytree(stage, keep, dirs_exist_ok=False)
            stage = keep
        print(f"\nDry run: repo contents in {stage}. Nothing uploaded.")
        return

    url = api.create_repo(repo_id, repo_type="model", private=a.private, exist_ok=True)
    print(f"Uploading to {url} ...")
    api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="model",
                      commit_message=a.commit_message)
    print(f"Done: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
