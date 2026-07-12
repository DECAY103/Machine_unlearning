from __future__ import annotations

import json
import os
import io
import time
import base64
import hashlib
import modal

# create image definition
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]",
        "torch==2.3.0",
        "torchvision==0.18.0",
        "diffusers==0.27.2",
        "accelerate==0.30.0",
        "transformers==4.40.2",
        "huggingface_hub==0.22.2",
        "scikit-learn==1.4.2",
        "pandas==2.2.2",
        "numpy==1.26.4",
        "Pillow==10.3.0",
    )
    .env({
        "HF_HUB_OFFLINE":       "1",
        "TRANSFORMERS_OFFLINE": "1",
        "DIFFUSERS_OFFLINE":    "1",
        "HF_DATASETS_OFFLINE":  "1",
    })
    .run_commands(
        "python -c \"from torchvision.models import resnet18; "
        "resnet18(weights='IMAGENET1K_V1')\"",
    )
)

# define volumes
volume       = modal.Volume.from_name("sisa",             create_if_missing=True)
data_volume  = modal.Volume.from_name("sisa-checkpoints", create_if_missing=True)

# mount points
CHECKPOINT_DIR = "/checkpoints"   # sisa volume mounted here
DATA_MOUNT_DIR = "/sisa-data"     # sisa-checkpoints volume mounted here

# model artefacts live directly in the sisa volume root
MODEL_DIR = "/checkpoints"

# raw data (CSV + images) live in the sisa-checkpoints volume root
DATA_DIR = "/sisa-data"

# initialize modal app
app = modal.App("sisa-unlearn", image=image)

# global configurations
CONFIG = {
    "num_shards":         5,
    "slices_per_shard":   4,
    "image_size":         64,
    "batch_size":         16,
    "train_steps":        50,
    "num_classes":        15,
    "extra_epochs":       3,
    "block_out_channels": (64, 128, 128, 256),
    "layers_per_block":   2,
    "down_block_types":   ("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
    "up_block_types":     ("AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
    "clf_slice_epochs":   2,
    "preview_class_id":   2,
}

# class label mappings
LABELS_MAP = {
    "Atelectasis": 0, "Cardiomegaly": 1, "Effusion": 2,  "Infiltration": 3,
    "Mass": 4,        "Nodule": 5,       "Pneumonia": 6, "Pneumothorax": 7,
    "Consolidation": 8,"Edema": 9,       "Emphysema": 10,"Fibrosis": 11,
    "Pleural_Thickening": 12, "Hernia": 13, "No Finding": 14,
}
ID_TO_LABEL = {v: k for k, v in LABELS_MAP.items()}

# no finding class index
NO_FINDING_IDX = LABELS_MAP["No Finding"]

# image normalization stats
_IMG_MEAN = [0.485, 0.456, 0.406]
_IMG_STD  = [0.229, 0.224, 0.225]

# cpu workers for loader
_NUM_WORKERS = min(4, os.cpu_count() or 1)


# compute sha256
def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()

# extract patient id from image filename
def _get_pid(img_id: str) -> int:
    base = os.path.splitext(img_id)[0]
    try:
        return int(base.split("_")[0])
    except ValueError:
        return -1


# merkle tree class for dataset verification
class MerkleTree:
    # constructor
    def __init__(self):
        self.leaves: dict = {}
        self.root: str | None = None

    # add leaf to tree
    def add_leaf(self, img_id: str, img_hash: str, salt: str):
        self.leaves[img_id] = {"hash": img_hash, "salt": salt, "pid": _get_pid(img_id)}
        self._recompute()

    # remove leaf from tree
    def remove_leaf(self, img_id: str) -> bool:
        if img_id not in self.leaves:
            return False
        del self.leaves[img_id]
        self._recompute()
        return True

    # dict conversion
    def to_dict(self) -> dict:
        return {"leaves": self.leaves, "root": self.root}

    # save tree to disk
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    # load tree from disk
    @classmethod
    def load(cls, path: str) -> "MerkleTree":
        with open(path) as f:
            d = json.load(f)
        mt = cls()
        mt.leaves = d["leaves"]
        mt.root   = d["root"]
        return mt

    # recompute merkle tree root hash
    def _recompute(self):
        if not self.leaves:
            self.root = None
            return
        layer = [v["hash"] for v in sorted(self.leaves.values(), key=lambda x: x["hash"])]
        while len(layer) > 1:
            if len(layer) % 2:
                layer.append(layer[-1])
            layer = [_sha256_str(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
        self.root = layer[0]


# infer unet architecture from saved checkpoint state dict
def _infer_unet_arch(sd: dict) -> dict:
    lpb = 0
    while f"down_blocks.0.resnets.{lpb}.conv1.weight" in sd:
        lpb += 1
    layers_per_block = max(lpb, 1)

    block_out_channels, b = [], 0
    while f"down_blocks.{b}.resnets.0.conv1.weight" in sd:
        k = (f"down_blocks.{b}.resnets.{layers_per_block-1}.conv2.weight"
             if f"down_blocks.{b}.resnets.{layers_per_block-1}.conv2.weight" in sd
             else f"down_blocks.{b}.resnets.0.conv2.weight")
        block_out_channels.append(sd[k].shape[0])
        b += 1

    if not block_out_channels:
        block_out_channels = [sd["conv_in.weight"].shape[0]]

    n = len(block_out_channels)

    return {
        "block_out_channels": block_out_channels,
        "layers_per_block":   layers_per_block,
        "down_block_types": ["AttnDownBlock2D" if f"down_blocks.{i}.attentions.0.to_q.weight" in sd
                              else "DownBlock2D" for i in range(n)],
        "up_block_types":   ["AttnUpBlock2D" if f"up_blocks.{i}.attentions.0.to_q.weight" in sd
                              else "UpBlock2D" for i in range(n)],
        "num_class_embeds": CONFIG["num_classes"],
        "image_size":       CONFIG["image_size"],
    }


# build diffusion model instance
def _build_diffusion_model(arch: dict):
    from diffusers import UNet2DModel
    return UNet2DModel(
        sample_size=arch["image_size"], in_channels=1, out_channels=1,
        layers_per_block=arch["layers_per_block"],
        block_out_channels=tuple(arch["block_out_channels"]),
        down_block_types=tuple(arch["down_block_types"]),
        up_block_types=tuple(arch["up_block_types"]),
        num_class_embeds=arch["num_class_embeds"],
    )


# load diffusion checkpoint safely
def _load_diffusion_safe(path: str, device: str, lr: float = 1e-4):
    import torch
    ckpt      = torch.load(path, map_location=device, weights_only=False)
    arch      = _infer_unet_arch(ckpt["model_state_dict"])
    model     = _build_diffusion_model(arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return model, optimizer, ckpt


# save diffusion model checkpoint
def _save_diffusion_ckpt(model, optimizer, meta: dict, path: str):
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "unet_arch": {
            "block_out_channels": list(CONFIG["block_out_channels"]),
            "layers_per_block":   CONFIG["layers_per_block"],
            "down_block_types":   list(CONFIG["down_block_types"]),
            "up_block_types":     list(CONFIG["up_block_types"]),
            "num_class_embeds":   CONFIG["num_classes"],
            "image_size":         CONFIG["image_size"],
        },
        **meta,
    }, path)


# build resnet18 classifier model
def _build_classifier(num_classes: int = 15):
    import torch.nn as nn
    from torchvision.models import resnet18

    class _Clf(nn.Module):
        # constructor
        def __init__(self):
            super().__init__()
            b = resnet18(weights="IMAGENET1K_V1")
            b.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(b.fc.in_features, num_classes))
            self.net = b
        # forward pass
        def forward(self, x): return self.net(x)

    return _Clf()


# load classifier checkpoint safely
def _load_classifier_safe(model, optimizer, path: str, device: str):
    import torch
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        sd   = ckpt.get("model_state_dict", {})

        has_resnet   = any(k.endswith("conv1.weight") for k in sd.keys())
        is_diffusion = "conv_in.weight" in sd
        if not has_resnet or is_diffusion:
            print(f"[INFO] _load_classifier_safe: {path} doesn't look like a classifier checkpoint — skipping")
            return None

        expected_prefix = next(
            (k.split(".")[0] for k in model.state_dict().keys()), "net"
        )
        actual_prefix = next(
            (k.split(".")[0] for k in sd.keys() if "conv1.weight" in k), None
        )
        if actual_prefix and actual_prefix != expected_prefix:
            print(f"[INFO] _load_classifier_safe: remapping prefix '{actual_prefix}' → '{expected_prefix}'")
            sd = {expected_prefix + k[len(actual_prefix):]: v for k, v in sd.items()}
            ckpt["model_state_dict"] = sd

        model.load_state_dict(sd)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return ckpt
    except Exception as exc:
        print(f"[WARNING] _load_classifier_safe: failed to load {path}: {exc}")
        return None


# save classifier model checkpoint
def _save_classifier_ckpt(model, optimizer, epoch: int, path: str):
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch":                epoch,
    }, path)


# load precalculated classifier thresholds
def _load_thresholds() -> "list[float]":
    import numpy as np
    thresh_path = os.path.join(MODEL_DIR, "classifier_thresholds.npy")
    if os.path.exists(thresh_path):
        arr = np.load(thresh_path)
        print(f"[INFO] _load_thresholds: calibrated thresholds loaded from {thresh_path}")
        return arr.tolist()
    print("[INFO] _load_thresholds: classifier_thresholds.npy not found — using 0.5 for all classes")
    return [0.5] * CONFIG["num_classes"]


# load label database from csv
def _load_label_csv() -> "dict[str, str]":
    import pandas as pd

    candidates = [
        os.path.join(DATA_DIR, "Data_Entry_2017.csv"),
        os.path.join(DATA_DIR, "data", "Data_Entry_2017.csv"),
        os.path.join(CHECKPOINT_DIR, "Data_Entry_2017.csv"),
        os.path.join(CHECKPOINT_DIR, "data", "Data_Entry_2017.csv"),
        os.path.join(CHECKPOINT_DIR, "Data", "Data_Entry_2017.csv"),
    ]
    csv_path = next((p for p in candidates if os.path.exists(p)), None)

    if csv_path is None:
        print(
            "[WARNING] _load_label_csv: Data_Entry_2017.csv not found in "
            f"{CHECKPOINT_DIR} — GT labels will fall back to mapper.json values. "
            "Upload the CSV to the sisa-checkpoints volume to fix this."
        )
        return {}

    try:
        df = pd.read_csv(csv_path, usecols=["Image Index", "Finding Labels"])
        lookup: dict[str, str] = dict(zip(df["Image Index"].str.strip(),
                                          df["Finding Labels"].str.strip()))
        print(f"[INFO] _load_label_csv: loaded {len(lookup):,} labels from {csv_path}")
        return lookup
    except KeyError as exc:
        print(
            f"[WARNING] _load_label_csv: expected columns 'Image Index' and "
            f"'Finding Labels' but got {exc}. Check the CSV header row."
        )
        return {}
    except Exception as exc:
        print(f"[WARNING] _load_label_csv: failed to parse {csv_path}: {exc}")
        return {}


# extract file base name safely
def _posix_basename(path: str) -> str:
    return os.path.basename(path.replace("\\", "/"))


# resolve local or mounted image path
def _resolve_image_path(path: str, previews_dir: str | None = None) -> str | None:
    if os.path.exists(path):
        return path

    basename = _posix_basename(path)
    if not basename:
        return None

    # primary: images live in sisa-checkpoints/data/
    for data_dir in (DATA_DIR, os.path.join(DATA_DIR, "data")):
        candidate = os.path.join(data_dir, basename)
        if os.path.exists(candidate):
            print(f"[INFO] _resolve_image_path: resolved '{basename}' via {data_dir}/")
            return candidate

    # fallback: legacy CHECKPOINT_DIR/data/ layout
    data_candidate = os.path.join(CHECKPOINT_DIR, "data", basename)
    if os.path.exists(data_candidate):
        print(f"[INFO] _resolve_image_path: resolved '{basename}' via CHECKPOINT_DIR/data/")
        return data_candidate

    if previews_dir:
        for candidate in [
            os.path.join(previews_dir, "images", basename),
            os.path.join(previews_dir, basename),
        ]:
            if os.path.exists(candidate):
                print(f"[INFO] _resolve_image_path: resolved '{basename}' via previews_dir")
                return candidate

    return None


# build diffusion model loader
def _make_diffusion_loader(slice_data, batch_size):
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from torchvision.io import read_image

    class DS(Dataset):
        # constructor
        def __init__(self, md):
            self.md = md
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
                transforms.Grayscale(),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ])
        # size of dataset
        def __len__(self): return len(self.md)
        # get image and class id
        def __getitem__(self, i):
            path, label_str = self.md[i]
            resolved = _resolve_image_path(path)
            try:
                img = self.tf(read_image(resolved or path))
                cid = LABELS_MAP.get(label_str.split("|")[0].strip(), LABELS_MAP["No Finding"])
                return img, torch.tensor(cid, dtype=torch.long)
            except Exception:
                return (torch.zeros((1, CONFIG["image_size"], CONFIG["image_size"])),
                        torch.tensor(LABELS_MAP["No Finding"], dtype=torch.long))

    return DataLoader(
        DS(slice_data), batch_size=batch_size, shuffle=True,
        num_workers=_NUM_WORKERS, pin_memory=True,
    )


# build classifier model loader
def _make_clf_loader(slice_data, batch_size):
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from torchvision.io import read_image

    CLF = 224

    class DS(Dataset):
        # constructor
        def __init__(self, md):
            self.md = md
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((CLF, CLF)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize(_IMG_MEAN, _IMG_STD),
            ])
        # size of dataset
        def __len__(self): return len(self.md)
        # get image and targets
        def __getitem__(self, i):
            path, label_str = self.md[i]
            resolved = _resolve_image_path(path)
            try:
                img = self.tf(read_image(resolved or path))
                vec = torch.zeros(len(LABELS_MAP))
                for c in label_str.split("|"):
                    c = c.strip()
                    if c in LABELS_MAP:
                        vec[LABELS_MAP[c]] = 1.0
                return img, vec
            except Exception:
                return torch.zeros((3, CLF, CLF)), torch.zeros(len(LABELS_MAP))

    return DataLoader(
        DS(slice_data), batch_size=batch_size, shuffle=False,
        num_workers=_NUM_WORKERS, pin_memory=True,
    )


# score images before deletion
def _score_images_before_deletion(
    image_paths: list[tuple[str, str]],
    clf_model,
    device: str,
    thresholds: list[float],
    previews_dir: str | None = None,
    image_b64_map: dict | None = None,
) -> list[dict]:
    import torch
    import numpy as np
    from torchvision import transforms
    from PIL import Image as PILImage

    CLF = 224
    tf  = transforms.Compose([
        transforms.Resize((CLF, CLF)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(_IMG_MEAN, _IMG_STD),
    ])

    clf_model.eval()
    results = []

    with torch.no_grad():
        for path, label_str in image_paths:
            basename = _posix_basename(path)
            entry: dict = {"image": basename, "ground_truth": label_str}

            pil_img = None

            resolved = _resolve_image_path(path, previews_dir)
            if resolved:
                try:
                    pil_img = PILImage.open(resolved).convert("RGB")
                except Exception as exc:
                    print(f"[WARNING] Could not open resolved path {resolved}: {exc}")

            if pil_img is None and image_b64_map:
                b64 = image_b64_map.get(basename) or image_b64_map.get(path)
                if b64:
                    try:
                        img_bytes = base64.b64decode(b64)
                        pil_img   = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                        print(f"[INFO] _score_images_before_deletion: scored '{basename}' from uploaded base64")
                    except Exception as exc:
                        print(f"[WARNING] Could not decode base64 for {basename}: {exc}")

            if pil_img is None:
                entry["error"] = (
                    f"Image file not found on Modal volume. "
                    f"Stored path: '{path}'. "
                    f"Upload the image on the Unlearn page to enable pre-deletion scoring."
                )
                results.append(entry)
                continue

            try:
                tensor = tf(pil_img).unsqueeze(0).to(device)
                logits = clf_model(tensor)
                probs  = torch.sigmoid(logits)[0].cpu().tolist()

                thresh_arr = np.array(thresholds)
                preds      = (np.array(probs) >= thresh_arr).astype(float)

                disease_classes = [c for c in range(CONFIG["num_classes"]) if c != NO_FINDING_IDX]
                if any(preds[c] for c in disease_classes):
                    preds[NO_FINDING_IDX] = 0.0

                top_probs, top_ids = torch.topk(torch.tensor(probs), k=3)
                top3 = [
                    {"label": ID_TO_LABEL[int(top_ids[k])],
                     "confidence": round(float(top_probs[k]) * 100, 2),
                     "predicted":  bool(preds[int(top_ids[k])])}
                    for k in range(3)
                ]

                true_labels = [l.strip() for l in label_str.split("|") if l.strip() in LABELS_MAP]
                correct     = all(preds[LABELS_MAP[l]] >= 0.5 for l in true_labels) if true_labels else False
                max_gt_conf = max((probs[LABELS_MAP[l]] for l in true_labels), default=0.0) if true_labels else 0.0

                entry.update({
                    "top3_predictions":        top3,
                    "predicted_correctly":     bool(correct),
                    "max_gt_label_confidence": round(max_gt_conf * 100, 2),
                    "all_label_confidences": {
                        ID_TO_LABEL[i]: {
                            "confidence_pct": round(p * 100, 2),
                            "threshold_pct":  round(float(thresholds[i]) * 100, 2),
                            "predicted":      bool(preds[i]),
                        }
                        for i, p in enumerate(probs)
                    },
                })
            except Exception as exc:
                entry["error"] = str(exc)

            results.append(entry)

    return results


# classify a single PIL image
def _classify_pil_image(pil_img, clf_model, device: str, thresholds: list[float]) -> dict:
    import torch
    import numpy as np
    from torchvision import transforms

    CLF = 224
    tf  = transforms.Compose([
        transforms.Resize((CLF, CLF)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(_IMG_MEAN, _IMG_STD),
    ])

    clf_model.eval()
    with torch.no_grad():
        tensor = tf(pil_img).unsqueeze(0).to(device)
        logits = clf_model(tensor)
        probs  = torch.sigmoid(logits)[0].cpu().tolist()

    thresh_arr = np.array(thresholds)
    preds      = (np.array(probs) >= thresh_arr).astype(float)

    disease_classes = [c for c in range(CONFIG["num_classes"]) if c != NO_FINDING_IDX]
    if any(preds[c] for c in disease_classes):
        preds[NO_FINDING_IDX] = 0.0

    top_probs, top_ids = torch.topk(torch.tensor(probs), k=3)
    top3 = [
        {"label":      ID_TO_LABEL[int(top_ids[k])],
         "confidence": round(float(top_probs[k]) * 100, 2),
         "predicted":  bool(preds[int(top_ids[k])])}
        for k in range(3)
    ]
    all_conf = {
        ID_TO_LABEL[i]: {
            "confidence_pct": round(p * 100, 2),
            "threshold_pct":  round(float(thresholds[i]) * 100, 2),
            "predicted":      bool(preds[i]),
        }
        for i, p in enumerate(probs)
    }

    return {
        "top3_predictions":      top3,
        "all_label_confidences": all_conf,
    }


# load default ensemble or model checkpoint
def _load_default_clf(device: str):
    import torch
    import re

    shard_paths: dict = {}
    for f in os.listdir(MODEL_DIR):
        m = re.match(r"clf_shard(\d+)_slice(\d+)\.pt", f)
        if m:
            s, sl = int(m.group(1)), int(m.group(2))
            if s not in shard_paths or sl > shard_paths[s][1]:
                shard_paths[s] = (os.path.join(MODEL_DIR, f), sl)

    models = []
    for s_idx, (path, _sl) in sorted(shard_paths.items()):
        clf = _build_classifier(CONFIG["num_classes"]).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=3e-4)
        if _load_classifier_safe(clf, opt, path, device) is not None:
            clf.eval()
            models.append(clf)
        else:
            print(f"[WARNING] _load_default_clf: skipping corrupt shard checkpoint {path}")

    if not models:
        for candidate_name in ("classifier_latest.pt", "classifier_best.pt"):
            candidate = os.path.join(MODEL_DIR, candidate_name)
            if not os.path.exists(candidate):
                continue
            clf = _build_classifier(CONFIG["num_classes"]).to(device)
            opt = torch.optim.AdamW(clf.parameters(), lr=3e-4)
            result = _load_classifier_safe(clf, opt, candidate, device)
            if result is not None:
                print(f"[INFO] _load_default_clf: loaded global fallback from {candidate_name}")
                clf.eval()
                return clf
            else:
                print(f"[WARNING] _load_default_clf: {candidate_name} is corrupt — skipping")

        print("[WARNING] _load_default_clf: no valid checkpoint found; using ImageNet-init weights")
        clf = _build_classifier(CONFIG["num_classes"]).to(device)
        clf.eval()
        return clf

    class SISAEnsemble(torch.nn.Module):
        # constructor
        def __init__(self, models):
            super().__init__()
            self.models = torch.nn.ModuleList(models)

        # forward pass
        def forward(self, x):
            probs      = [torch.sigmoid(m(x)) for m in self.models]
            mean_probs = torch.mean(torch.stack(probs), dim=0)
            mean_probs = torch.clamp(mean_probs, 1e-7, 1.0 - 1e-7)
            # return logits
            return torch.log(mean_probs / (1.0 - mean_probs))

    print(f"[INFO] _load_default_clf: built SISA ensemble from {len(models)} shard(s)")
    return SISAEnsemble(models).to(device)


# placeholder to compute forget set loss
def _compute_forget_set_loss(
    forget_set: list[tuple[str, str]],
    retain_set: list[tuple[str, str]],
    holdout_set: list[tuple[str, str]],
    diff_model,
    device: str,
) -> dict:
    # placeholder loss values
    forget_loss  = None
    retain_loss  = None
    holdout_loss = None
    return {
        "forget_loss":  forget_loss,
        "retain_loss":  retain_loss,
        "holdout_loss": holdout_loss,
    }


# unlearner helper class
class SISAUnlearner:
    MAPPER_FILE   = os.path.join(MODEL_DIR, "mapper.json")
    MERKLE_FILE   = os.path.join(MODEL_DIR, "merkle_tree.json")
    CLF_CKPT      = os.path.join(MODEL_DIR, "classifier_best.pt")
    CLF_CKPT_POST = os.path.join(MODEL_DIR, "classifier_latest.pt")
    THRESH_FILE   = os.path.join(MODEL_DIR, "classifier_thresholds.npy")
    PREVIEWS_DIR  = os.path.join(MODEL_DIR, "previews")
    REPORT_FILE   = os.path.join(MODEL_DIR, "unlearn_report.json")

    # constructor
    def __init__(self, device: str):
        self.device = device

        if not os.path.exists(self.MAPPER_FILE):
            raise FileNotFoundError(
                f"mapper.json not found at {self.MAPPER_FILE}. "
                "Mount the sisa-checkpoints volume with pre-trained artefacts."
            )
        with open(self.MAPPER_FILE) as f:
            self.mapper: dict = json.load(f)

        self.merkle = MerkleTree.load(self.MERKLE_FILE) if os.path.exists(self.MERKLE_FILE) \
                      else MerkleTree()

        self.label_lookup: dict[str, str] = _load_label_csv()

        self.shards: list[list] = [[] for _ in range(CONFIG["num_shards"])]
        for img_id, info in self.mapper.items():
            s = info.get("shard", 0)
            if 0 <= s < CONFIG["num_shards"]:
                label = self.label_lookup.get(img_id, info.get("label", "No Finding"))
                self.shards[s].append((info["path"], label))

        import torch
        self.clf_model     = _build_classifier(CONFIG["num_classes"]).to(device)
        self.clf_optimizer = torch.optim.AdamW(self.clf_model.parameters(), lr=3e-4)
        if os.path.exists(self.CLF_CKPT):
            result = _load_classifier_safe(self.clf_model, self.clf_optimizer, self.CLF_CKPT, device)
            if result is None:
                print(
                    f"[WARNING] SISAUnlearner.__init__: failed to load classifier "
                    f"weights from {self.CLF_CKPT}. Pre-deletion scores will use "
                    "random/ImageNet-init weights."
                )

        self.thresholds = _load_thresholds()
        os.makedirs(self.PREVIEWS_DIR, exist_ok=True)

        # compute class alphas with default fallback
        try:
            # Collect all train samples to compute class alphas
            all_train_samples = []
            for s in self.shards:
                all_train_samples.extend(s)
            
            if all_train_samples:
                import numpy as np
                counts = np.zeros(CONFIG["num_classes"])
                for _, label_str in all_train_samples:
                    for c in label_str.split("|"):
                        c = c.strip()
                        if c in LABELS_MAP:
                            counts[LABELS_MAP[c]] += 1.0
                pos_rate = counts / max(len(all_train_samples), 1)
                pos_rate = np.clip(pos_rate, 1e-4, 1.0 - 1e-4)
                self.alphas = (1.0 - pos_rate).tolist()
                for name, a in zip(LABELS_MAP.keys(), self.alphas):
                    print(f"[INFO] SISAUnlearner: class {name} alpha = {a:.4f}")
            else:
                self.alphas = 0.25 # default fallback
        except Exception as e:
            print(f"[WARNING] SISAUnlearner: failed to compute alphas ({e}) - using default 0.25")
            self.alphas = 0.25 # default fallback

    # get diffusion slice checkpoint path
    def _diff_slice_path(self, s: int, sl: int) -> str:
        return os.path.join(MODEL_DIR, f"shard{s}_slice{sl}.pt")

    # get classifier slice checkpoint path
    def _clf_slice_path(self, s: int, sl: int) -> str:
        return os.path.join(MODEL_DIR, f"clf_shard{s}_slice{sl}.pt")

    # find latest diffusion checkpoint file
    def _latest_diffusion_ckpt(self) -> str | None:
        pts = [
            os.path.join(MODEL_DIR, f)
            for f in os.listdir(MODEL_DIR)
            if (f.endswith(".pt")
                and not f.startswith("clf_")
                and not f.startswith("classifier"))
        ]
        return max(pts, key=os.path.getmtime) if pts else None

    # retrain a specific diffusion slice
    def _retrain_diff_slice(self, s: int, sl: int, data: list, model, opt):
        import torch
        import torch.nn.functional as F
        from diffusers import DDPMScheduler

        sched  = DDPMScheduler(num_train_timesteps=100)
        loader = _make_diffusion_loader(data, CONFIG["batch_size"])
        scaler = torch.amp.GradScaler("cuda")
        model.train()

        loader_iter = iter(loader)

        for _ in range(CONFIG["train_steps"]):
            try:
                imgs, lbls = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                try:
                    imgs, lbls = next(loader_iter)
                except StopIteration:
                    break

            if imgs.shape[0] == 0:
                continue

            imgs = imgs.to(self.device, non_blocking=True)
            lbls = lbls.to(self.device, non_blocking=True)
            noise = torch.randn_like(imgs)
            t     = torch.randint(0, 100, (imgs.shape[0],), device=self.device)

            with torch.amp.autocast("cuda"):
                output = model(sched.add_noise(imgs, noise, t), t, class_labels=lbls).sample
                loss   = F.mse_loss(output, noise)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        _save_diffusion_ckpt(model, opt, {"shard": s, "slice": sl},
                              self._diff_slice_path(s, sl))

    # retrain a specific classifier slice
    def _retrain_clf_slice(self, s: int, sl: int, data: list, model, opt):
        import torch
        import torch.nn as nn
        import numpy as np

        if not data:
            return

        # FocalLossWithLogits implementation matching local benchmark
        class FocalLossWithLogits(nn.Module):
            # constructor
            def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
                super().__init__()
                self.alpha = alpha
                self.gamma = gamma
                self.reduction = reduction

            # forward pass
            def forward(self, logits, targets):
                logits = logits.float()
                targets = targets.float()
                # sigmoid layer
                probs = torch.sigmoid(logits)
                probs = torch.clamp(probs, 1e-7, 1.0 - 1e-7)
                # binary cross entropy
                bce_loss = -targets * torch.log(probs) - (1.0 - targets) * torch.log(1.0 - probs)
                # p_t is the probability of the correct class
                p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
                # focal weight
                focal_weight = (1.0 - p_t) ** self.gamma
                loss = focal_weight * bce_loss

                if self.alpha is not None:
                    if isinstance(self.alpha, (list, np.ndarray, torch.Tensor)):
                        alpha_tensor = torch.as_tensor(self.alpha, dtype=logits.dtype, device=logits.device)
                        alpha_weight = alpha_tensor * targets + (1.0 - alpha_tensor) * (1.0 - targets)
                        loss = alpha_weight * loss
                    elif self.alpha >= 0:
                        alpha_weight = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
                        loss = alpha_weight * loss

                if self.reduction == 'mean': # mean is common
                    return loss.mean()
                elif self.reduction == 'sum':
                    return loss.sum()
                return loss

        loader    = _make_clf_loader(data, CONFIG["batch_size"])
        criterion = FocalLossWithLogits(alpha=self.alphas)
        scaler    = torch.amp.GradScaler("cuda")
        model.train()

        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        for _ in range(CONFIG.get("clf_slice_epochs", 2)):
            for imgs, lbls in loader:
                if imgs.shape[0] == 0:
                    continue
                imgs = imgs.to(self.device, non_blocking=True)
                lbls = lbls.to(self.device, non_blocking=True)
                # clear prev batch weights
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = criterion(model(imgs), lbls)
                # backpass
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

        _save_classifier_ckpt(model, opt, sl, self._clf_slice_path(s, sl))

    # unlearn a list of images
    def unlearn(self, image_ids: list[str], image_b64_map: dict | None = None) -> dict:
        import torch

        root_before  = self.merkle.root
        t_start      = time.perf_counter()
        removed_info = {}
        not_found    = []
        impact       = {}

        print(f"[INFO] unlearn: starting — {len(image_ids)} image(s) requested")
        print(f"[INFO] unlearn: merkle root BEFORE = {root_before}")

        score_inputs = []
        for img_id in image_ids:
            entry = self.mapper.get(img_id)
            if entry:
                label = self.label_lookup.get(img_id, entry.get("label", "No Finding"))
                score_inputs.append((entry["path"], label))
            else:
                print(f"[WARNING] unlearn: image_id '{img_id}' not found in mapper.json")

        print(f"[INFO] unlearn: {len(score_inputs)} image(s) found in mapper for scoring")

        print("[INFO] unlearn: running PRE-deletion scoring …")
        pre_deletion_scores = _score_images_before_deletion(
            score_inputs,
            self.clf_model,
            self.device,
            self.thresholds,
            previews_dir=self.PREVIEWS_DIR,
            image_b64_map=image_b64_map or {},
        )
        scored_before    = [s for s in pre_deletion_scores if "error" not in s]
        n_correct_before = sum(1 for s in scored_before if s.get("predicted_correctly", False))
        print(
            f"[INFO] unlearn: PRE-deletion → {n_correct_before}/{len(scored_before)} correct, "
            f"{len(pre_deletion_scores) - len(scored_before)} errored"
        )

        for img_id in image_ids:
            entry = self.mapper.get(img_id)
            if entry is None:
                not_found.append(img_id)
                continue

            s_idx, sl_idx = entry["shard"], entry["slice"]
            removed_info[img_id] = {
                "hash":  entry["hash"],
                "salt":  entry["salt"],
                "pid":   entry["pid"],
                "shard": s_idx,
                "slice": sl_idx,
                "path":  entry["path"],
                "label": self.label_lookup.get(img_id, entry.get("label", "No Finding")),
            }
            self.merkle.remove_leaf(img_id)
            del self.mapper[img_id]
            path = entry["path"]
            self.shards[s_idx] = [i for i in self.shards[s_idx] if i[0] != path]
            impact[s_idx] = min(impact.get(s_idx, 9999), sl_idx)
            print(f"[INFO] unlearn: removed '{img_id}' from shard={s_idx} slice={sl_idx}")

        if not removed_info:
            print("[INFO] unlearn: no images removed — returning no_op")
            return {
                "status":               "no_op",
                "unlearn_time_seconds": round(time.perf_counter() - t_start, 4),
                "not_found_ids":        not_found,
                "merkle_root_before":   root_before,
                "merkle_root_after":    self.merkle.root,
                "pre_deletion_accuracy": {
                    "correctly_predicted_count": n_correct_before,
                    "total_scored":              len(scored_before),
                    "total_requested":           len(pre_deletion_scores),
                    "accuracy_pct":              round(n_correct_before / max(len(scored_before), 1) * 100, 2),
                    "avg_gt_confidence_pct":     round(
                        sum(s.get("max_gt_label_confidence", 0) for s in scored_before)
                        / max(len(scored_before), 1), 2),
                },
                "pre_deletion_per_image": pre_deletion_scores,
            }

        clf_retrained = []
        clf_model     = None
        clf_opt       = None

        print(f"[INFO] unlearn: retraining {len(impact)} shard(s): {sorted(impact.keys())}")

        for s_idx, start_sl in sorted(impact.items()):
            shard_data = self.shards[s_idx]
            n          = CONFIG["slices_per_shard"]
            sz         = max(1, len(shard_data) // n)
            slices     = [shard_data[i:i+sz] for i in range(0, len(shard_data), sz)][:n]

            print(f"[INFO] unlearn: shard {s_idx} — retraining slices {start_sl}…{len(slices)-1} "
                  f"({len(shard_data)} samples total)")

            prev_diff = self._diff_slice_path(s_idx, start_sl - 1)
            if start_sl > 0 and os.path.exists(prev_diff):
                print(f"[INFO] unlearn: loading diffusion seed from {prev_diff}")
                diff_model, diff_opt, _ = _load_diffusion_safe(prev_diff, self.device)
            else:
                latest = self._latest_diffusion_ckpt()
                if latest:
                    print(f"[INFO] unlearn: loading diffusion seed from latest ckpt {latest}")
                    diff_model, diff_opt, _ = _load_diffusion_safe(latest, self.device)
                else:
                    print("[INFO] unlearn: no diffusion checkpoint found — initialising from scratch")
                    diff_model = _build_diffusion_model({
                        "image_size":         CONFIG["image_size"],
                        "block_out_channels": list(CONFIG["block_out_channels"]),
                        "layers_per_block":   CONFIG["layers_per_block"],
                        "down_block_types":   list(CONFIG["down_block_types"]),
                        "up_block_types":     list(CONFIG["up_block_types"]),
                        "num_class_embeds":   CONFIG["num_classes"],
                    }).to(self.device)
                    diff_opt = torch.optim.AdamW(diff_model.parameters(), lr=1e-4)

            clf_model = _build_classifier(CONFIG["num_classes"]).to(self.device)
            clf_model.load_state_dict(self.clf_model.state_dict())
            clf_opt   = torch.optim.AdamW(clf_model.parameters(), lr=3e-4)

            prev_clf = self._clf_slice_path(s_idx, start_sl - 1)
            if start_sl > 0 and os.path.exists(prev_clf):
                print(f"[INFO] unlearn: loading clf seed from {prev_clf}")
                _load_classifier_safe(clf_model, clf_opt, prev_clf, self.device)

            for sl_idx in range(start_sl, len(slices)):
                sl_data = slices[sl_idx]
                print(f"[INFO] unlearn: retraining diff shard={s_idx} slice={sl_idx} "
                      f"({len(sl_data)} samples)")
                self._retrain_diff_slice(s_idx, sl_idx, sl_data, diff_model, diff_opt)
                print(f"[INFO] unlearn: retraining clf  shard={s_idx} slice={sl_idx}")
                self._retrain_clf_slice(s_idx, sl_idx, sl_data, clf_model, clf_opt)
                ckpt_path = self._clf_slice_path(s_idx, sl_idx)
                clf_retrained.append(ckpt_path)
                print(f"[INFO] unlearn: clf checkpoint written → {ckpt_path}")

        if clf_retrained and clf_model is not None:
            _save_classifier_ckpt(clf_model, clf_opt, -1, self.CLF_CKPT_POST)
            print(f"[INFO] unlearn: saved post-unlearn classifier → {self.CLF_CKPT_POST}")

        with open(self.MAPPER_FILE, "w") as f:
            json.dump(self.mapper, f, indent=2)
        self.merkle.save(self.MERKLE_FILE)

        elapsed    = time.perf_counter() - t_start
        root_after = self.merkle.root
        print(f"[INFO] unlearn: merkle root AFTER = {root_after}")

        print("[INFO] unlearn: rebuilding SISA ensemble from fresh checkpoints for POST-deletion scoring …")
        try:
            after_clf = _load_default_clf(self.device)
            print("[INFO] unlearn: fresh SISA ensemble loaded OK")
        except Exception as exc:
            print(f"[WARNING] unlearn: _load_default_clf failed ({exc}); "
                  "falling back to last in-memory clf_model for after-scoring")
            after_clf = clf_model if clf_model is not None else self.clf_model

        after_clf.eval()
        print("[INFO] unlearn: running POST-deletion scoring …")
        post_deletion_scores = _score_images_before_deletion(
            score_inputs,
            after_clf,
            self.device,
            self.thresholds,
            previews_dir=self.PREVIEWS_DIR,
            image_b64_map=image_b64_map or {},
        )
        scored_after    = [s for s in post_deletion_scores if "error" not in s]
        n_correct_after = sum(1 for s in scored_after if s.get("predicted_correctly", False))
        avg_conf_after  = (
            sum(s.get("max_gt_label_confidence", 0) for s in scored_after)
            / max(len(scored_after), 1)
        )
        print(
            f"[INFO] unlearn: POST-deletion → {n_correct_after}/{len(scored_after)} correct "
            f"(was {n_correct_before}/{len(scored_before)} before)"
        )

        avg_conf_before = (
            sum(s.get("max_gt_label_confidence", 0) for s in scored_before)
            / max(len(scored_before), 1)
        )

        report = {
            "status":                     "ok",
            "unlearn_time_seconds":       round(elapsed, 4),
            "images_requested":           list(image_ids),
            "images_removed":             list(removed_info.keys()),
            "not_found_ids":              not_found,
            "merkle_root_before":         root_before,
            "merkle_root_after":          root_after,
            "shards_retrained":           sorted(impact.keys()),
            "clf_checkpoints_retrained":  clf_retrained,
            "removed_image_details":      removed_info,
            "pre_deletion_accuracy": {
                "correctly_predicted_count": n_correct_before,
                "total_scored":              len(scored_before),
                "total_requested":           len(pre_deletion_scores),
                "accuracy_pct":              round(n_correct_before / max(len(scored_before), 1) * 100, 2),
                "avg_gt_confidence_pct":     round(avg_conf_before, 2),
            },
            "pre_deletion_per_image":     pre_deletion_scores,
            "post_deletion_accuracy": {
                "correctly_predicted_count": n_correct_after,
                "total_scored":              len(scored_after),
                "total_requested":           len(post_deletion_scores),
                "accuracy_pct":              round(n_correct_after / max(len(scored_after), 1) * 100, 2),
                "avg_gt_confidence_pct":     round(avg_conf_after, 2),
            },
            "post_deletion_per_image":    post_deletion_scores,
            "merkle_tree_snapshot":       self.merkle.to_dict(),
        }

        with open(self.REPORT_FILE, "w") as f:
            json.dump(report, f, indent=2)

        print(
            f"[INFO] unlearn: DONE in {elapsed:.1f}s — "
            f"before={report['pre_deletion_accuracy']['accuracy_pct']}% "
            f"after={report['post_deletion_accuracy']['accuracy_pct']}%"
        )
        return report


# run unlearning endpoint via modal
@app.function(
    volumes={CHECKPOINT_DIR: volume, DATA_MOUNT_DIR: data_volume},
    gpu="T4",
    timeout=3600,
    memory=8192,
)
def run_unlearn(image_ids: list[str]) -> dict:
    import torch
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    unlearner = SISAUnlearner(device=device)
    report    = unlearner.unlearn(image_ids)
    volume.commit()
    return report


# unlearning fast api endpoint
@app.function(
    volumes={CHECKPOINT_DIR: volume, DATA_MOUNT_DIR: data_volume},
    gpu="T4",
    timeout=3600,
    memory=8192,
)
@modal.fastapi_endpoint(method="POST", label="unlearn")
def unlearn_endpoint(body: dict) -> dict:
    import torch
    image_ids     = body.get("image_ids", [])
    image_b64_map = body.get("image_b64_map", {})

    if not image_ids:
        return {"error": "No image_ids provided."}

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    unlearner = SISAUnlearner(device=device)
    report    = unlearner.unlearn(image_ids, image_b64_map=image_b64_map)
    volume.commit()
    return report


# classify image fast api endpoint
@app.function(
    volumes={CHECKPOINT_DIR: volume, DATA_MOUNT_DIR: data_volume},
    gpu="T4",
    timeout=300,
    memory=4096,
)
@modal.fastapi_endpoint(method="POST", label="classify")
def classify_endpoint(body: dict) -> dict:
    from PIL import Image
    import torch

    volume.reload()

    img_b64  = body.get("image_b64", "")
    filename = body.get("filename", "uploaded_image")

    if not img_b64:
        return {"error": "No image_b64 provided."}

    try:
        img_bytes = base64.b64decode(img_b64)
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return {"error": f"Could not decode image: {e}"}

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    clf_model = _load_default_clf(device)

    thresh_path = os.path.join(MODEL_DIR, "classifier_thresholds.npy")
    thresholds  = _load_thresholds()
    thresh_src  = "calibrated" if os.path.exists(thresh_path) else "flat_0.5"

    result = _classify_pil_image(pil_img, clf_model, device, thresholds)
    result["filename"]          = filename
    result["thresholds_source"] = thresh_src
    return result


# calculate accuracy fast api endpoint
@app.function(
    volumes={CHECKPOINT_DIR: volume, DATA_MOUNT_DIR: data_volume},
    gpu="T4",
    timeout=600,
    memory=4096,
)
@modal.fastapi_endpoint(method="POST", label="accuracy")
def accuracy_endpoint(body: dict) -> dict:
    from PIL import Image
    import torch
    import numpy as np
    from torchvision import transforms

    volume.reload()

    images = body.get("images", [])
    if not images:
        return {"error": "No images provided."}

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    clf_model = _load_default_clf(device)
    clf_model.eval()

    thresholds = _load_thresholds()

    CLF = 224
    tf  = transforms.Compose([
        transforms.Resize((CLF, CLF)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(_IMG_MEAN, _IMG_STD),
    ])

    per_image_results = []
    n_correct = 0

    for item in images:
        filename    = item.get("filename", "unknown")
        img_b64     = item.get("image_b64", "")
        true_labels = item.get("true_labels", ["No Finding"])

        entry: dict = {"image": filename, "ground_truth": true_labels}

        if not img_b64:
            entry["error"] = "No image_b64 provided for this image."
            per_image_results.append(entry)
            continue

        try:
            img_bytes = base64.b64decode(img_b64)
            pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            entry["error"] = f"Could not decode image: {e}"
            per_image_results.append(entry)
            continue

        try:
            tensor = tf(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = clf_model(tensor)
                probs  = torch.sigmoid(logits)[0].cpu().tolist()

            thresh_arr = np.array(thresholds)
            preds      = (np.array(probs) >= thresh_arr).astype(float)

            disease_classes = [c for c in range(CONFIG["num_classes"]) if c != NO_FINDING_IDX]
            if any(preds[c] for c in disease_classes):
                preds[NO_FINDING_IDX] = 0.0

            top_probs, top_ids = torch.topk(torch.tensor(probs), k=3)
            top3 = [
                {"label":      ID_TO_LABEL[int(top_ids[k])],
                 "confidence": round(float(top_probs[k]) * 100, 2),
                 "predicted":  bool(preds[int(top_ids[k])])}
                for k in range(3)
            ]
            all_conf = {
                ID_TO_LABEL[i]: {
                    "confidence_pct": round(p * 100, 2),
                    "threshold_pct":  round(float(thresholds[i]) * 100, 2),
                    "predicted":      bool(preds[i]),
                }
                for i, p in enumerate(probs)
            }

            valid_labels = [l for l in true_labels if l in LABELS_MAP]
            correct      = (
                all(preds[LABELS_MAP[l]] >= 0.5 for l in valid_labels)
                if valid_labels else False
            )
            max_gt_conf  = (
                max(probs[LABELS_MAP[l]] for l in valid_labels)
                if valid_labels else 0.0
            )

            if correct:
                n_correct += 1

            entry.update({
                "top3_predictions":        top3,
                "all_label_confidences":   all_conf,
                "predicted_correctly":     bool(correct),
                "max_gt_label_confidence": round(max_gt_conf * 100, 2),
            })

        except Exception as exc:
            entry["error"] = str(exc)

        per_image_results.append(entry)

    total    = len(per_image_results)
    scored   = [e for e in per_image_results if "error" not in e]
    acc_pct  = round(n_correct / max(len(scored), 1) * 100, 2)
    avg_conf = round(
        sum(e.get("max_gt_label_confidence", 0) for e in scored)
        / max(len(scored), 1),
        2,
    )

    return {
        "summary": {
            "total_images":           total,
            "correctly_predicted":    n_correct,
            "accuracy_pct":           acc_pct,
            "avg_max_confidence_pct": avg_conf,
        },
        "per_image": per_image_results,
    }


# local entrypoint execution helper
@app.local_entrypoint()
def main(image_ids: str = ""):
    ids = [x.strip() for x in image_ids.split(",") if x.strip()]
    if not ids:
        print("Usage: modal run modal_unlearn.py --image-ids 'id1.png,id2.png'")
        return
    report = run_unlearn.remote(ids)
    print(json.dumps(report, indent=2))
