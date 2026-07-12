#!/usr/bin/env python3
import os
import sys
import json
import time
import random
import argparse
import hashlib
import uuid
import numpy as np
from PIL import Image

# PyTorch and Torchvision imports
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    from torchvision.models import resnet18
    from sklearn.metrics import roc_auc_score
except ImportError:
    print("[ERROR] PyTorch, Torchvision, NumPy, or Pillow is not installed.")
    print("Please install dependencies: pip install torch torchvision numpy pillow scikit-learn")
    sys.exit(1)

# labels definition
LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia", "No Finding"
]
LABELS_MAP = {lbl: idx for idx, lbl in enumerate(LABELS)}
NO_FINDING_IDX = LABELS_MAP["No Finding"]

# image normalization stats matching backend
_IMG_MEAN = [0.485, 0.456, 0.406]
_IMG_STD  = [0.229, 0.224, 0.225]


# extract file base name safely
def _posix_basename(path: str) -> str:
    return os.path.basename(path.replace("\\", "/"))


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


# merkle tree class for dataset verification matching backend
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


# generate default mapper and merkle tree files if missing
def generate_default_mapper(images_dir, checkpoints_dir):
    print("[LOCAL] mapper.json not found. Automatically generating default mapper...")
    import pandas as pd
    
    # scan images
    img_files = []
    if os.path.exists(images_dir):
        for root, _, files in os.walk(images_dir):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_files.append((f, os.path.join(root, f)))
    
    if not img_files:
        print("[WARNING] No local images found to map. Creating empty/simulated mapper entries...")
        for i in range(100):
            img_files.append((f"{i:08d}_000.png", f"simulated_path_{i}.png"))
            
    # Load csv labels if possible
    csv_lookup = {}
    if os.path.exists("Data_Entry_2017.csv"):
        try:
            df = pd.read_csv("Data_Entry_2017.csv", usecols=["Image Index", "Finding Labels", "Patient ID"])
            for _, row in df.iterrows():
                csv_lookup[str(row["Image Index"]).strip()] = {
                    "label": str(row["Finding Labels"]).strip(),
                    "patient_id": int(row["Patient ID"])
                }
            print(f"[LOCAL] Loaded {len(csv_lookup):,} labels from Data_Entry_2017.csv for mapper generation.")
        except Exception as e:
            print(f"[WARNING] Failed to load Data_Entry_2017.csv: {e}")
            
    mapper = {}
    random.seed(42)
    
    merkle = MerkleTree()
    
    for filename, path in img_files:
        info = csv_lookup.get(filename, {
            "label": "No Finding" if random.random() > 0.3 else "Infiltration|Effusion",
            "patient_id": random.randint(10000, 99999)
        })
        
        # assign split
        r = random.random()
        if r < 0.8:
            split = "train"
        elif r < 0.9:
            split = "val"
        else:
            split = "test"
            
        # assign SISA shard and slice
        shard = random.randint(0, 4)
        slice_idx = random.randint(0, 3)
        
        # compute salt and hash
        salt = uuid.uuid4().hex[:8]
        img_hash = hashlib.sha256((salt + filename).encode()).hexdigest()
        
        mapper[filename] = {
            "path": path,
            "split": split,
            "shard": shard,
            "slice": slice_idx,
            "label": info["label"],
            "patient_id": info["patient_id"],
            "salt": salt,
            "hash": img_hash,
            "pid": info["patient_id"]
        }
        
        # add to merkle tree
        merkle.add_leaf(filename, img_hash, salt)
        
    # save mapper and merkle tree
    with open("mapper.json", "w") as f:
        json.dump(mapper, f, indent=2)
    print(f"[LOCAL] Generated mapper.json with {len(mapper)} entries.")
    
    merkle.save(os.path.join(checkpoints_dir, "merkle_tree.json"))
    merkle.save("merkle_tree.json")
    print(f"[LOCAL] Generated merkle_tree.json with root: {merkle.root}")


# load labels from csv database
def load_labels_csv() -> "dict[str, str]":
    if not os.path.exists("Data_Entry_2017.csv"):
        print("[WARNING] Data_Entry_2017.csv not found locally — using default labels")
        return {}
    try:
        import pandas as pd
        df = pd.read_csv("Data_Entry_2017.csv", usecols=["Image Index", "Finding Labels"])
        lookup = dict(zip(df["Image Index"].str.strip(), df["Finding Labels"].str.strip()))
        print(f"[LOCAL] Loaded {len(lookup):,} labels from Data_Entry_2017.csv")
        return lookup
    except Exception as e:
        print(f"[WARNING] Failed to load Data_Entry_2017.csv: {e}")
        return {}


# scan image folders recursively
def scan_images_directory(images_dir: str) -> "dict[str, str]":
    print(f"[LOCAL] Scanning {images_dir} recursively for images...")
    img_map = {}
    if not os.path.exists(images_dir):
        print(f"[WARNING] Images directory {images_dir} does not exist!")
        return img_map
    for root, _, files in os.walk(images_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_map[f] = os.path.join(root, f)
    print(f"[LOCAL] Found {len(img_map):,} images in directory.")
    return img_map


# custom xray dataset class matching backend processing
class XRayDataset(Dataset):
    # constructor
    def __init__(self, data_list, img_map, transform, image_size=224):
        self.data_list = data_list
        self.img_map = img_map
        self.transform = transform
        self.image_size = image_size
        
    # size of dataset
    def __len__(self):
        return len(self.data_list)
        
    # get image and one hot encoded labels
    def __getitem__(self, idx):
        path, label_str = self.data_list[idx]
        basename = _posix_basename(path)
        img_path = self.img_map.get(basename)
        
        if not img_path or not os.path.exists(img_path):
            return torch.zeros((3, self.image_size, self.image_size)), torch.zeros(len(LABELS))
                
        try:
            img = Image.open(img_path).convert("RGB")
            img = self.transform(img)
            
            vec = torch.zeros(len(LABELS))
            for c in label_str.split("|"):
                c = c.strip()
                if c in LABELS_MAP:
                    vec[LABELS_MAP[c]] = 1.0
            return img, vec
        except Exception:
            return torch.zeros((3, self.image_size, self.image_size)), torch.zeros(len(LABELS))


# compute per class alpha weights
def compute_class_alphas(data_list):
    counts = np.zeros(len(LABELS))
    for _, label_str in data_list:
        for c in label_str.split("|"):
            c = c.strip()
            if c in LABELS_MAP:
                counts[LABELS_MAP[c]] += 1.0
    pos_rate = counts / max(len(data_list), 1)
    pos_rate = np.clip(pos_rate, 1e-4, 1.0 - 1e-4)
    alphas = (1.0 - pos_rate).tolist()
    return alphas


# sigmoid focal loss class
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
                alpha = torch.as_tensor(self.alpha, dtype=logits.dtype, device=logits.device)
                alpha_weight = alpha * targets + (1.0 - alpha) * (1.0 - targets)
                loss = alpha_weight * loss
            elif self.alpha >= 0:
                alpha_weight = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
                loss = alpha_weight * loss
            
        if self.reduction == 'mean': # mean is common 
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# build resnet18 classifier model matching backend prefix structure
def build_classifier(num_classes=15):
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


# sisa ensemble wrapper matching backend averaging method
class SISAEnsemble(nn.Module):
    # constructor
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    # forward pass
    def forward(self, x):
        probs = [torch.sigmoid(m(x)) for m in self.models]
        mean_probs = torch.mean(torch.stack(probs), dim=0)
        mean_probs = torch.clamp(mean_probs, 1e-7, 1.0 - 1e-7)
        # return logits 
        return torch.log(mean_probs / (1.0 - mean_probs))


# model training execution function
def train_model(model, loader, epochs, device, lr=3e-4, alpha=None):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = FocalLossWithLogits(alpha=alpha)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    
    for epoch in range(epochs):
        running_loss = 0.0
        num_batches = 0
        for imgs, lbls in loader:
            if imgs.shape[0] == 0:
                continue
            imgs = imgs.to(device)
            lbls = lbls.to(device)
            
            # clear prev batch weights 
            optimizer.zero_grad(set_to_none=True)
            
            if scaler:
                with torch.amp.autocast("cuda"):
                    loss = criterion(model(imgs), lbls)
                # backpass 
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = criterion(model(imgs), lbls)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
            running_loss += loss.item()
            num_batches += 1
            
        epoch_loss = running_loss / num_batches if num_batches > 0 else 0.0
        print(f"      Epoch {epoch+1:02d}/{epochs:02d} - Loss: {epoch_loss:.4f}")
    return optimizer


# load calibrated thresholds or fall back to 0.5
def load_thresholds(ckpt_dir, filename="classifier_thresholds.npy"):
    path = os.path.join(ckpt_dir, filename)
    if not os.path.exists(path) and os.path.exists(filename):
        path = filename
    if os.path.exists(path):
        try:
            t = np.load(path).tolist()
            print(f"[LOCAL] Loaded thresholds from {path}")
            return t
        except Exception:
            pass
    print(f"[LOCAL] Using default 0.5 thresholds for classification ({filename})")
    return [0.5] * len(LABELS)


# calibrate class decision thresholds to maximize f1 score
def calibrate_thresholds(model, dataset, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=min(4, os.cpu_count() or 1))
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for imgs, lbls in loader:
            if imgs.shape[0] == 0:
                continue
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(lbls.numpy())
            
    if not all_probs:
        return [0.5] * len(LABELS)
        
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    thresholds = []
    for c in range(len(LABELS)):
        best_thresh = 0.5
        best_f1 = 0.0
        target = all_targets[:, c]
        if np.sum(target) > 0:
            for thresh in np.linspace(0.05, 0.95, 19):
                preds = (all_probs[:, c] >= thresh).astype(float)
                tp = np.sum((preds == 1.0) & (target == 1.0))
                fp = np.sum((preds == 1.0) & (target == 0.0))
                fn = np.sum((preds == 0.0) & (target == 1.0))
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
        thresholds.append(float(best_thresh))
    return thresholds


# evaluate macro averaged auc of models
def evaluate_auc(model, dataset, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=min(4, os.cpu_count() or 1))
    
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for imgs, lbls in loader:
            if imgs.shape[0] == 0:
                continue
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(lbls.numpy())
            
    if not all_probs:
        return 0.0
        
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    class_aucs = []
    for c in range(all_targets.shape[1]):
        y_true = all_targets[:, c]
        y_score = all_probs[:, c]
        if len(np.unique(y_true)) > 1:
            class_aucs.append(roc_auc_score(y_true, y_score))
            
    if not class_aucs:
        return 0.0
    return float(np.mean(class_aucs))


# score subset of images and return predictions
def score_images(data_list, model, device, img_map, thresholds, image_size=224):
    model.eval()
    results = []
    
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(_IMG_MEAN, _IMG_STD)
    ])
    
    for path, label_str in data_list:
        basename = _posix_basename(path)
        img_path = img_map.get(basename)
        
        if not img_path or not os.path.exists(img_path):
            results.append({
                "image": basename,
                "ground_truth": label_str,
                "max_gt_label_confidence": 0.0,
                "predicted_correctly": False,
                "all_label_confidences": {}
            })
            continue
                
        try:
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.sigmoid(logits)[0].cpu().tolist()
                
            preds = {}
            for i, name in enumerate(LABELS):
                prob = probs[i]
                thresh = thresholds[i]
                preds[name] = {
                    "confidence": prob,
                    "predicted": prob >= thresh
                }
                
            # post process multi label no finding rule
            disease_classes = [c for c in LABELS if c != "No Finding"]
            has_disease = any(preds[c]["predicted"] for c in disease_classes)
            if has_disease:
                preds["No Finding"]["predicted"] = False
                
            true_labels = [c.strip() for c in label_str.split("|") if c.strip()]
            correct = True
            for tl in true_labels:
                if tl in LABELS and not preds[tl]["predicted"]:
                    correct = False
                    break
            if not true_labels:
                correct = False
                
            gt_confs = [preds[tl]["confidence"] for tl in true_labels if tl in preds]
            max_gt_conf = max(gt_confs) if gt_confs else 0.0
            
            results.append({
                "image": basename,
                "ground_truth": label_str,
                "max_gt_label_confidence": max_gt_conf,
                "predicted_correctly": correct,
                "all_label_confidences": preds
            })
        except Exception:
            results.append({
                "image": basename,
                "ground_truth": label_str,
                "max_gt_label_confidence": 0.0,
                "predicted_correctly": False,
                "all_label_confidences": {}
            })
            
    return results


# main training benchmark execution
def main():
    parser = argparse.ArgumentParser(description="Local ResNet18 SISA X-Ray Machine Unlearning Benchmark")
    parser.add_argument("--subset-size", type=int, default=500, help="Number of images in training subset (-1 for all)")
    parser.add_argument("--epochs", type=int, default=2, help="Number of classifier epochs per SISA slice")
    parser.add_argument("--images-dir", type=str, default="/home/res/Downloads/archive", help="Local images directory")
    parser.add_argument("--checkpoints-dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test-split", type=float, default=0.1, help="Test split ratio")
    parser.add_argument("--image-size", type=int, default=224, help="Image size for training and inference")
    parser.add_argument("--unlearn-patient", type=int, default=-1, help="Patient ID to unlearn (-1 for auto)")
    parser.add_argument("--unlearn-size", type=int, default=10, help="Fallback random size to unlearn")
    parser.add_argument("--unlearn-images", type=str, default="", help="Comma-separated list of image filenames to unlearn/delete")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoints instead of retraining")
    args = parser.parse_args()

    os.makedirs(args.checkpoints_dir, exist_ok=True)

    # auto generate mapper.json if not present
    if not os.path.exists("mapper.json"):
        generate_default_mapper(args.images_dir, args.checkpoints_dir)
        
    if not args.resume:
        # clear old local checkpoints
        for f in os.listdir(args.checkpoints_dir):
            if f.endswith(".pt") or f.endswith(".npy"):
                try:
                    os.remove(os.path.join(args.checkpoints_dir, f))
                except Exception:
                    pass
                
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[LOCAL] ResNet18 configs: subset_size={args.subset_size}, epochs={args.epochs}, device={device}")
    
    with open("mapper.json", "r") as f:
        full_mapper = json.load(f)
        
    print("[LOCAL] building image existence map...")
    img_map = {}
    for k, v in full_mapper.items():
        if os.path.exists(v["path"]):
            img_map[k] = v["path"]
        elif os.path.exists(os.path.join(args.images_dir, k)):
            img_map[k] = os.path.join(args.images_dir, k)
    print(f"[LOCAL] Verified {len(img_map):,} images present on disk.")

    train_keys_all = [k for k, v in full_mapper.items() if v["split"] == "train" and k in img_map]
    val_keys_all = [k for k, v in full_mapper.items() if v["split"] == "val" and k in img_map]
    test_keys_all = [k for k, v in full_mapper.items() if v["split"] == "test" and k in img_map]

    print(f"[LOCAL] total split: Train={len(train_keys_all):,}, Val={len(val_keys_all):,}, Test={len(test_keys_all):,}")

    if args.subset_size > 0:
        subset_size = min(args.subset_size, len(img_map))
        num_val = int(subset_size * args.val_split)
        num_test = int(subset_size * args.test_split)
        num_train = subset_size - num_val - num_test

        random.seed(42)
        train_keys = random.sample(train_keys_all, min(num_train, len(train_keys_all)))
        val_keys = random.sample(val_keys_all, min(num_val, len(val_keys_all)))
        test_keys = random.sample(test_keys_all, min(num_test, len(test_keys_all)))
    else:
        train_keys = train_keys_all
        val_keys = val_keys_all
        test_keys = test_keys_all

    print(f"[LOCAL] Active Split : Train={len(train_keys):,}, Val={len(val_keys):,}, Test={len(test_keys):,}")
    
    num_shards = 5
    slices_per_shard = 4
    shards_slices = [[[] for _ in range(slices_per_shard)] for _ in range(num_shards)]
    
    for k in train_keys:
        entry = full_mapper[k]
        s_idx = entry["shard"]
        sl_idx = entry["slice"]
        shards_slices[s_idx][sl_idx].append((entry["path"], entry["label"]))
        
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(_IMG_MEAN, _IMG_STD)
    ])
    
    whole_data = [(full_mapper[k]["path"], full_mapper[k]["label"]) for k in train_keys]
    
    print("[LOCAL] computing per-class alpha weights...")
    train_alphas = compute_class_alphas(whole_data)
    for name, a in zip(LABELS, train_alphas):
        print(f"  - {name}: alpha = {a:.4f}")

    print(f"[LOCAL] Training {num_shards} SISA shards sequentially...")
    t_sisa_train_start = time.perf_counter()
    
    # SISA Shard slice training
    for s_idx in range(num_shards):
        clf_model = build_classifier().to(device)
        
        for sl_idx in range(slices_per_shard):
            sl_data = shards_slices[s_idx][sl_idx]
            ckpt_path = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx}.pt")
            
            if args.resume and os.path.exists(ckpt_path):
                print(f"  [SISA] Loading existing Shard {s_idx} Slice {sl_idx} from {ckpt_path}...")
                ckpt = torch.load(ckpt_path, map_location=device)
                clf_model.load_state_dict(ckpt["model_state_dict"])
                continue
                
            if not sl_data:
                if sl_idx > 0:
                    prev_ckpt = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx-1}.pt")
                    if os.path.exists(prev_ckpt):
                        torch.save(torch.load(prev_ckpt), ckpt_path)
                continue
            
            print(f"  [SISA] Training Shard {s_idx} Slice {sl_idx} on {len(sl_data)} samples...")
            num_workers = min(4, os.cpu_count() or 1)
            loader = DataLoader(
                XRayDataset(sl_data, img_map, transform, image_size=args.image_size),
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=num_workers
            )
            optimizer = train_model(clf_model, loader, args.epochs, device, lr=args.lr, alpha=train_alphas)
            
            # save in format backend expects
            torch.save({
                "model_state_dict": clf_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": sl_idx,
            }, ckpt_path)
            
    sisa_train_time = time.perf_counter() - t_sisa_train_start
    print(f"[LOCAL] SISA Initial Training completed in {sisa_train_time:.2f} seconds.")
    
    # Train whole model
    t_whole_start = time.perf_counter()
    whole_ckpt_file = os.path.join(args.checkpoints_dir, "whole_model.pt")
    whole_model = build_classifier().to(device)
    
    if args.resume and os.path.exists(whole_ckpt_file):
        print(f"[LOCAL] loading existing Whole Model from {whole_ckpt_file}...")
        ckpt = torch.load(whole_ckpt_file, map_location=device)
        whole_model.load_state_dict(ckpt["model_state_dict"])
        whole_train_time = 0.0
    else:
        print(f"[LOCAL] training Whole Model (No SISA) on all {len(train_keys)} train samples...")
        num_workers = min(4, os.cpu_count() or 1)
        whole_loader = DataLoader(
            XRayDataset(whole_data, img_map, transform, image_size=args.image_size),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers
        )
        optimizer = train_model(whole_model, whole_loader, args.epochs, device, lr=args.lr, alpha=train_alphas)
        
        # save whole model checkpoints
        torch.save({
            "model_state_dict": whole_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": args.epochs,
        }, whole_ckpt_file)
        
        # also save fallback classifier for backend
        torch.save({
            "model_state_dict": whole_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": args.epochs,
        }, os.path.join(args.checkpoints_dir, "classifier_best.pt"))
        
        whole_train_time = time.perf_counter() - t_whole_start
        print(f"[LOCAL] whole model training completed in {whole_train_time:.2f} seconds.")
    
    whole_thresholds_file = os.path.join(args.checkpoints_dir, "whole_classifier_thresholds.npy")
    sisa_thresholds_file = os.path.join(args.checkpoints_dir, "classifier_thresholds.npy") # saved as default backend file
    
    # rebuild SISA Ensemble
    ensemble_models = []
    for s_idx in range(num_shards):
        clf = build_classifier().to(device)
        loaded = False
        for sl_idx in range(slices_per_shard - 1, -1, -1):
            ckpt_path = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx}.pt")
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                clf.load_state_dict(ckpt["model_state_dict"])
                clf.eval()
                ensemble_models.append(clf)
                loaded = True
                break
        if not loaded:
            clf.eval()
            ensemble_models.append(clf)
            
    ensemble_model = SISAEnsemble(ensemble_models).to(device)
    
    val_data = [(full_mapper[k]["path"], full_mapper[k]["label"]) for k in val_keys]
    if val_data:
        cal_dataset = XRayDataset(val_data, img_map, transform, image_size=args.image_size)
    else:
        cal_dataset = XRayDataset(whole_data, img_map, transform, image_size=args.image_size)
        
    # calibrate Whole model thresholds
    if not os.path.exists(whole_thresholds_file):
        print("[LOCAL] Calibrating Whole Model thresholds...")
        whole_thresholds = calibrate_thresholds(whole_model, cal_dataset, device)
        np.save(whole_thresholds_file, np.array(whole_thresholds))
    else:
        whole_thresholds = np.load(whole_thresholds_file).tolist()
        
    # calibrate SISA thresholds
    if not os.path.exists(sisa_thresholds_file):
        print("[LOCAL] Calibrating SISA Ensemble thresholds...")
        sisa_thresholds = calibrate_thresholds(ensemble_model, cal_dataset, device)
        np.save(sisa_thresholds_file, np.array(sisa_thresholds))
    else:
        sisa_thresholds = np.load(sisa_thresholds_file).tolist()
    
    # baseline evaluations
    print("[LOCAL] Evaluating baseline accuracies...")
    eval_train_data = [(full_mapper[k]["path"], full_mapper[k]["label"]) for k in train_keys]
    eval_val_data = [(full_mapper[k]["path"], full_mapper[k]["label"]) for k in val_keys]
    eval_test_data = [(full_mapper[k]["path"], full_mapper[k]["label"]) for k in test_keys]
    
    def get_auc(data_list, model):
        if not data_list:
            return 0.0
        dataset = XRayDataset(data_list, img_map, transform, image_size=args.image_size)
        return evaluate_auc(model, dataset, device)

    sisa_train_auc = get_auc(eval_train_data, ensemble_model)
    whole_train_auc = get_auc(eval_train_data, whole_model)
    sisa_val_auc = get_auc(eval_val_data, ensemble_model) if eval_val_data else 0.0
    whole_val_auc = get_auc(eval_val_data, whole_model) if eval_val_data else 0.0
    sisa_test_auc = get_auc(eval_test_data, ensemble_model) if eval_test_data else 0.0
    whole_test_auc = get_auc(eval_test_data, whole_model) if eval_test_data else 0.0
    
    # select target images to unlearn
    unlearn_targets = []
    unlearn_patient_id = args.unlearn_patient
    
    if args.unlearn_images:
        targets_split = [t.strip() for t in args.unlearn_images.split(",") if t.strip()]
        unlearn_targets = [k for k in targets_split if k in train_keys]
        print(f"[LOCAL] Specified {len(unlearn_targets)} images to unlearn.")
    elif unlearn_patient_id > 0:
        unlearn_targets = [k for k in train_keys if full_mapper[k].get("patient_id") == unlearn_patient_id]
            
    if not unlearn_targets:
        non_no_finding = [k for k in train_keys if full_mapper[k].get("label") != "No Finding"]
        if non_no_finding:
            by_shard_slice = {}
            for k in non_no_finding:
                s_idx = full_mapper[k].get("shard")
                sl_idx = full_mapper[k].get("slice")
                if s_idx is not None and sl_idx is not None:
                    by_shard_slice.setdefault((s_idx, sl_idx), []).append(k)
            
            slice3_candidates = [(s, sl) for (s, sl) in by_shard_slice.keys() if sl == 3]
            random.shuffle(slice3_candidates)
            
            selected = False
            for (s, sl) in slice3_candidates:
                candidates = by_shard_slice[(s, sl)]
                if len(candidates) >= args.unlearn_size:
                    unlearn_targets = random.sample(candidates, args.unlearn_size)
                    print(f"[LOCAL] Selected {len(unlearn_targets)} images from Shard {s} Slice {sl}.")
                    selected = True
                    break
            if not selected:
                unlearn_targets = random.sample(non_no_finding, min(args.unlearn_size, len(non_no_finding)))
        else:
            unlearn_targets = random.sample(train_keys, min(args.unlearn_size, len(train_keys)))
            
    print(f"[LOCAL] Target images to unlearn: {unlearn_targets}")
    target_data = [(full_mapper[k]["path"], full_mapper[k]["label"]) for k in unlearn_targets]
    
    whole_target_results = score_images(target_data, whole_model, device, img_map, whole_thresholds, image_size=args.image_size)
    sisa_pre_target_results = score_images(target_data, ensemble_model, device, img_map, sisa_thresholds, image_size=args.image_size)
    
    # perform SISA Unlearning
    print(f"[LOCAL] performing SISA UNLEARNING on {len(unlearn_targets)} images...")
    t_unlearn_start = time.perf_counter()
    
    impact = {}
    for img_id in unlearn_targets:
        entry = full_mapper[img_id]
        s_idx, sl_idx = entry["shard"], entry["slice"]
        if s_idx not in impact or sl_idx < impact[s_idx]:
            impact[s_idx] = sl_idx
            
    unlearn_paths = {full_mapper[k]["path"] for k in unlearn_targets}
    for s_idx in range(num_shards):
        for sl_idx in range(slices_per_shard):
            shards_slices[s_idx][sl_idx] = [x for x in shards_slices[s_idx][sl_idx] if x[0] not in unlearn_paths]
            
    # retrain SISA slice classifiers
    for s_idx, start_sl in sorted(impact.items()):
        clf_model = build_classifier().to(device)
        
        if start_sl > 0:
            prev_ckpt = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{start_sl-1}.pt")
            if os.path.exists(prev_ckpt):
                ckpt = torch.load(prev_ckpt, map_location=device)
                clf_model.load_state_dict(ckpt["model_state_dict"])
                print(f"  [UNLEARN] Shard {s_idx}: Restored slice {start_sl-1} checkpoint.")
                
        for sl_idx in range(start_sl, slices_per_shard):
            sl_data = shards_slices[s_idx][sl_idx]
            ckpt_path = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx}_unlearned.pt")
            if not sl_data:
                if sl_idx > 0:
                    prev_ckpt = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx-1}_unlearned.pt")
                    if not os.path.exists(prev_ckpt):
                        prev_ckpt = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx-1}.pt")
                    if os.path.exists(prev_ckpt):
                        torch.save(torch.load(prev_ckpt), ckpt_path)
                continue
            
            print(f"  [UNLEARN] retraining Shard {s_idx} Slice {sl_idx} on {len(sl_data)} samples...")
            num_workers = min(4, os.cpu_count() or 1)
            loader = DataLoader(
                XRayDataset(sl_data, img_map, transform, image_size=args.image_size),
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=num_workers
            )
            optimizer = train_model(clf_model, loader, args.epochs, device, lr=args.lr, alpha=train_alphas)
            torch.save({
                "model_state_dict": clf_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": sl_idx,
            }, ckpt_path)
            
    unlearn_time = time.perf_counter() - t_unlearn_start
    print(f"[LOCAL] SISA UNLEARNING completed in {unlearn_time:.2f} seconds.")
    
    # rebuild SISA Ensemble post unlearning
    post_ensemble_models = []
    for s_idx in range(num_shards):
        clf = build_classifier().to(device)
        loaded = False
        for sl_idx in range(slices_per_shard - 1, -1, -1):
            ckpt_path = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx}_unlearned.pt")
            if not os.path.exists(ckpt_path):
                ckpt_path = os.path.join(args.checkpoints_dir, f"clf_shard{s_idx}_slice{sl_idx}.pt")
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                clf.load_state_dict(ckpt["model_state_dict"])
                clf.eval()
                post_ensemble_models.append(clf)
                loaded = True
                break
        if not loaded:
            clf.eval()
            post_ensemble_models.append(clf)
            
    post_ensemble = SISAEnsemble(post_ensemble_models).to(device)
    sisa_post_target_results = score_images(target_data, post_ensemble, device, img_map, sisa_thresholds, image_size=args.image_size)
    sisa_test_auc_post = get_auc(eval_test_data, post_ensemble) if eval_test_data else 0.0

    # generate report
    print("\n" + "=" * 65)
    print("                LOCAL BENCHMARK EXECUTION REPORT (RESNET-18)")
    print("=" * 65)
    print(f"Dataset Total Subset Size:          {len(train_keys)+len(val_keys)+len(test_keys)} images")
    print(f"  - Train Split Size:               {len(train_keys)} images")
    print(f"  - Val Split Size:                 {len(val_keys)} images")
    print(f"  - Test Split Size:                {len(test_keys)} images")
    print(f"Number of Unlearned Images:         {len(unlearn_targets)} images")
    print("-" * 65)
    print(f"SISA Ensemble Train AUC:            {sisa_train_auc:.4f}")
    print(f"Whole Model Train AUC:              {whole_train_auc:.4f}")
    print(f"SISA Ensemble Val AUC:              {sisa_val_auc:.4f}")
    print(f"Whole Model Val AUC:                {whole_val_auc:.4f}")
    print(f"SISA Ensemble Test AUC:             {sisa_test_auc:.4f}")
    if eval_test_data:
        print(f"SISA Ens. Test AUC (Post-Unlearn):  {sisa_test_auc_post:.4f}")
    print(f"Whole Model Test AUC:               {whole_test_auc:.4f}")
    print("-" * 65)
    print(f"SISA Initial Training Time:         {sisa_train_time:.2f} seconds")
    print(f"Whole Model Training Time:          {whole_train_time:.2f} seconds")
    print(f"SISA Unlearning Time (Retrain):     {unlearn_time:.2f} seconds")
    print(f"Whole Model Unlearning (Retrain):   {whole_train_time:.2f} seconds (estimated)")
    
    speedup = whole_train_time / max(unlearn_time, 1e-4)
    print(f"SISA Speedup for erasures:          {speedup:.2f}x faster")
    print("=" * 65)
    
    sisa_tgt_conf_before = sum(x["max_gt_label_confidence"] for x in sisa_pre_target_results) / len(sisa_pre_target_results) if sisa_pre_target_results else 0.0
    sisa_tgt_conf_after = sum(x["max_gt_label_confidence"] for x in sisa_post_target_results) / len(sisa_post_target_results) if sisa_post_target_results else 0.0
    whole_tgt_conf = sum(x["max_gt_label_confidence"] for x in whole_target_results) / len(whole_target_results) if whole_target_results else 0.0
    
    print("\n[Average Target Label Confidence Comparison]")
    print(f"Whole Model Target Confidence:      {whole_tgt_conf * 100:.2f}%")
    print(f"SISA Target Confidence (Before):    {sisa_tgt_conf_before * 100:.2f}%")
    print(f"SISA Target Confidence (After):     {sisa_tgt_conf_after * 100:.2f}%")


if __name__ == "__main__":
    main()
