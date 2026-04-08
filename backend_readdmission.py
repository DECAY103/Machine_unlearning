"""
SISA + BERT Backend on Modal
==============================
Architecture:
  - Dataset split into NUM_SHARDS shards, each shard into NUM_SLICES slices
  - BERT (distilbert-base-uncased) fine-tuned per shard as a text classifier
  - Unlearning: identify which shard holds the target encounter_id,
    retrain that shard from scratch (only on slices that don't contain the ID)
  - Merkle tree over shard model hashes proves integrity
"""

import modal
import os
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# ── Modal setup ────────────────────────────────────────────────────────────────
app = modal.App("sisa-bert-diabetic")

VOLUME_NAME = "sisa-model-store"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
MOUNT_PATH = "/model_store"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]",
        "torch==2.2.2",
        "transformers==4.40.0",
        "scikit-learn==1.4.2",
        "pandas==2.2.2",
        "numpy==1.26.4",
        "datasets==2.19.0",
        "accelerate==0.30.0",
    )
)

# ── Constants ──────────────────────────────────────────────────────────────────
NUM_SHARDS = 5
NUM_SLICES = 4
MODEL_NAME = "distilbert-base-uncased"
LABEL2ID = {"NO": 0, ">30": 1, "<30": 2}
ID2LABEL = {0: "NO", 1: ">30", 2: "<30"}
MAX_LEN = 128

# ── Feature engineering ────────────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "payer_code", "medical_specialty",
    "max_glu_serum", "A1Cresult", "metformin", "repaglinide", "nateglinide",
    "chlorpropamide", "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
    "troglitazone", "tolazamide", "examide", "citoglipton", "insulin",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone", "change", "diabetesMed",
]
NUMERIC_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]

def row_to_text(row: pd.Series) -> str:
    """Convert a patient record row into a natural-language text sequence for BERT."""
    parts = []
    for col in CATEGORICAL_COLS:
        val = str(row.get(col, "unknown")).strip()
        if val not in ("?", "nan", "None", ""):
            parts.append(f"{col.replace('_', ' ')}: {val}")
    for col in NUMERIC_COLS:
        val = row.get(col, None)
        if pd.notna(val):
            parts.append(f"{col.replace('_', ' ')}: {int(val)}")
    diag = str(row.get("diag_1", "")).split(".")[0]
    if diag not in ("?", "nan", ""):
        parts.append(f"primary diagnosis: {diag}")
    return " | ".join(parts)

def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.replace("?", np.nan)
    df = df[df["readmitted"].isin(["NO", ">30", "<30"])].reset_index(drop=True)
    df["label"] = df["readmitted"].map(LABEL2ID)
    df["text"] = df.apply(row_to_text, axis=1)
    return df[["encounter_id", "text", "label"]]

# ── Merkle tree ────────────────────────────────────────────────────────────────
def hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def compute_merkle_root(hashes: list) -> str:
    if not hashes:
        return hashlib.sha256(b"empty").hexdigest()
    layer = [hashlib.sha256(h.encode()).digest() for h in hashes]
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        layer = [
            hashlib.sha256(layer[i] + layer[i + 1]).digest()
            for i in range(0, len(layer), 2)
        ]
    return layer[0].hex()

def _shard_model_path(store_path: str, shard_id: int) -> str | None:
    """Return the model weights path for a shard, preferring safetensors over pytorch bin."""
    safetensors = f"{store_path}/shard_{shard_id}/model.safetensors"
    pytorch_bin = f"{store_path}/shard_{shard_id}/pytorch_model.bin"
    if os.path.exists(safetensors):
        return safetensors
    if os.path.exists(pytorch_bin):
        return pytorch_bin
    return None

def get_merkle_root(store_path: str) -> str:
    """Hash each shard's model weights file (safetensors or pytorch bin) into a Merkle root."""
    hashes = []
    for s in range(NUM_SHARDS):
        model_path = _shard_model_path(store_path, s)
        if model_path:
            hashes.append(hash_file(model_path))
        else:
            hashes.append(hashlib.sha256(f"missing_shard_{s}".encode()).hexdigest())
    return compute_merkle_root(hashes)

# ── Core training logic ────────────────────────────────────────────────────────
def train_shard(shard_id: int, df_shard: pd.DataFrame, store_path: str, epochs: int = 2):
    """Fine-tune DistilBERT on one shard's data."""
    import torch
    from transformers import (
        DistilBertTokenizerFast,
        DistilBertForSequenceClassification,
        Trainer,
        TrainingArguments,
        EarlyStoppingCallback,
    )
    from datasets import Dataset
    from sklearn.model_selection import train_test_split

    shard_dir = f"{store_path}/shard_{shard_id}"
    os.makedirs(shard_dir, exist_ok=True)

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    # Train/val split
    if len(df_shard) > 20:
        df_train, df_val = train_test_split(df_shard, test_size=0.15, random_state=42, stratify=df_shard["label"])
    else:
        df_train, df_val = df_shard, df_shard

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=MAX_LEN, padding="max_length")

    ds_train = Dataset.from_pandas(df_train[["text", "label"]].reset_index(drop=True))
    ds_val   = Dataset.from_pandas(df_val[["text", "label"]].reset_index(drop=True))
    ds_train = ds_train.map(tokenize, batched=True)
    ds_val   = ds_val.map(tokenize, batched=True)
    ds_train.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    ds_val.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    args = TrainingArguments(
        output_dir=shard_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    trainer.save_model(shard_dir)
    tokenizer.save_pretrained(shard_dir)
    print(f"[Shard {shard_id}] Training complete → {shard_dir}")

def predict_with_ensemble(text: str, store_path: str) -> dict:
    """Run inference across all shards and average probabilities."""
    import torch
    from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

    all_probs = []
    for s in range(NUM_SHARDS):
        shard_dir = f"{store_path}/shard_{s}"
        if not os.path.exists(f"{shard_dir}/config.json"):
            continue
        tokenizer = DistilBertTokenizerFast.from_pretrained(shard_dir)
        model = DistilBertForSequenceClassification.from_pretrained(shard_dir)
        model.eval()
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN, padding="max_length")
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()
        all_probs.append(probs)

    if not all_probs:
        return {"NO": 33.3, ">30": 33.3, "<30": 33.4}

    avg = np.mean(all_probs, axis=0)
    return {
        "NO":    round(float(avg[0]) * 100, 2),
        ">30":   round(float(avg[1]) * 100, 2),
        "<30":   round(float(avg[2]) * 100, 2),
    }

# ── Modal endpoints ────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=3600,
    memory=8192,
)
def train_all_shards():
    """
    Initial training: partition dataset into shards × slices, train each shard.
    Saves shard index map and slice membership to volume.
    """
    df_raw = pd.read_csv("/model_store/diabetic_data.csv", on_bad_lines="skip", low_memory=False)
    df = prepare_df(df_raw)
    print(f"Dataset ready: {len(df)} rows, label dist: {df['label'].value_counts().to_dict()}")

    # Shuffle and assign shard IDs
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df["shard_id"] = df.index % NUM_SHARDS
    df["slice_id"] = (df.index // NUM_SHARDS) % NUM_SLICES

    # Save the full index map {encounter_id → (shard_id, slice_id)}
    index_map = {
        int(row["encounter_id"]): {"shard_id": int(row["shard_id"]), "slice_id": int(row["slice_id"])}
        for _, row in df.iterrows()
    }
    with open(f"{MOUNT_PATH}/index_map.json", "w") as f:
        json.dump(index_map, f)

    # Save per-shard encounter_id lists (for unlearning audit)
    shard_ids_map = {}
    for s in range(NUM_SHARDS):
        shard_ids_map[s] = df[df["shard_id"] == s]["encounter_id"].tolist()
    with open(f"{MOUNT_PATH}/shard_ids_map.json", "w") as f:
        json.dump({str(k): v for k, v in shard_ids_map.items()}, f)

    # Train each shard
    for s in range(NUM_SHARDS):
        df_shard = df[df["shard_id"] == s].reset_index(drop=True)
        print(f"\n=== Training shard {s} ({len(df_shard)} rows) ===")
        train_shard(s, df_shard, MOUNT_PATH, epochs=2)

    root = get_merkle_root(MOUNT_PATH)
    with open(f"{MOUNT_PATH}/merkle_root.txt", "w") as f:
        f.write(root)

    volume.commit()
    print(f"\nAll shards trained. Merkle root: {root}")
    return {"status": "ok", "merkle_root": root, "num_shards": NUM_SHARDS}


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=60,
    memory=8192,
)
def classify(csv_b64: str) -> dict:
    """
    Classify one or more patient records from a base64-encoded CSV.
    Returns per-record probabilities for NO / >30 / <30.
    """
    import base64
    import io

    csv_bytes = base64.b64decode(csv_b64)
    df_input = pd.read_csv(io.StringIO(csv_bytes.decode()))
    df_input = df_input.replace("?", np.nan)

    results = []
    for _, row in df_input.iterrows():
        text = row_to_text(row)
        probs = predict_with_ensemble(text, MOUNT_PATH)
        results.append({
            "encounter_id": str(row.get("encounter_id", "unknown")),
            "probabilities": probs,
        })

    return {"status": "ok", "predictions": results}


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=3600,
    memory=8192,
)
def unlearn(encounter_ids: list) -> dict:
    """
    SISA Unlearning:
    1. Look up which shard each encounter_id belongs to
    2. Remove the encounter_id(s) from the shard's data
    3. Retrain that shard from scratch on remaining data
    4. Update index_map, shard_ids_map, Merkle root
    """
    # Load index map
    index_map_path = f"{MOUNT_PATH}/index_map.json"
    if not os.path.exists(index_map_path):
        return {"status": "error", "message": "Model not trained yet. Run /train first."}

    with open(index_map_path) as f:
        index_map = json.load(f)

    with open(f"{MOUNT_PATH}/shard_ids_map.json") as f:
        shard_ids_map = {int(k): v for k, v in json.load(f).items()}

    # Figure out which shards are affected
    shards_to_retrain = set()
    not_found = []
    for eid in encounter_ids:
        eid_str = str(int(eid))
        if eid_str in index_map:
            shards_to_retrain.add(index_map[eid_str]["shard_id"])
            del index_map[eid_str]
        else:
            not_found.append(eid)

    if not shards_to_retrain and not_found:
        return {"status": "error", "message": f"Encounter IDs not found: {not_found}"}

    # Remove from shard_ids_map
    encounter_ids_int = [int(e) for e in encounter_ids]
    for s in shards_to_retrain:
        shard_ids_map[s] = [eid for eid in shard_ids_map[s] if eid not in encounter_ids_int]

    # Reload original dataset to get texts/labels for remaining records
    df_raw = pd.read_csv("/model_store/diabetic_data.csv", on_bad_lines="skip", low_memory=False)
    df_full = prepare_df(df_raw)

    # Retrain each affected shard
    for s in shards_to_retrain:
        remaining_ids = set(shard_ids_map[s])
        df_shard = df_full[df_full["encounter_id"].isin(remaining_ids)].reset_index(drop=True)
        print(f"[Unlearn] Retraining shard {s} on {len(df_shard)} records (removed {encounter_ids})")

        if len(df_shard) < 5:
            print(f"[Unlearn] Shard {s} too small to retrain, skipping model update.")
        else:
            import shutil
            shard_dir = f"{MOUNT_PATH}/shard_{s}"
            if os.path.exists(shard_dir):
                shutil.rmtree(shard_dir)
            train_shard(s, df_shard, MOUNT_PATH, epochs=2)

    # Persist updated maps
    with open(index_map_path, "w") as f:
        json.dump(index_map, f)
    with open(f"{MOUNT_PATH}/shard_ids_map.json", "w") as f:
        json.dump({str(k): v for k, v in shard_ids_map.items()}, f)

    # Recompute Merkle root
    new_root = get_merkle_root(MOUNT_PATH)
    with open(f"{MOUNT_PATH}/merkle_root.txt", "w") as f:
        f.write(new_root)

    volume.commit()

    return {
        "status": "ok",
        "unlearned_ids": encounter_ids,
        "not_found_ids": not_found,
        "shards_retrained": list(shards_to_retrain),
        "merkle_root_after": new_root,
        "remaining_records_in_shards": {str(s): len(shard_ids_map[s]) for s in shards_to_retrain},
    }


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    timeout=30,
)
def get_status() -> dict:
    """Return current Merkle root and training status."""
    root_path  = f"{MOUNT_PATH}/merkle_root.txt"
    index_path = f"{MOUNT_PATH}/index_map.json"

    if not os.path.exists(root_path):
        return {"status": "untrained", "merkle_root": None, "total_records": 0}

    with open(root_path) as f:
        root = f.read().strip()

    total = 0
    if os.path.exists(index_path):
        with open(index_path) as f:
            total = len(json.load(f))

    shard_status = {}
    for s in range(NUM_SHARDS):
        model_path = _shard_model_path(MOUNT_PATH, s)
        shard_status[f"shard_{s}"] = "trained" if model_path else "missing"

    return {
        "status": "trained",
        "merkle_root": root,
        "total_records": total,
        "shard_status": shard_status,
    }


# ── Web endpoints (FastAPI on Modal) ──────────────────────────────────────────

@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=120,
    memory=8192,
)
@modal.fastapi_endpoint(method="POST", label="sisa-classify")
def classify_endpoint(body: dict) -> dict:
    return classify.local(body["csv_b64"])


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=3600,
    memory=8192,
)
@modal.fastapi_endpoint(method="POST", label="sisa-unlearn")
def unlearn_endpoint(body: dict) -> dict:
    return unlearn.local(body["encounter_ids"])


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    timeout=30,
)
@modal.fastapi_endpoint(method="GET", label="sisa-status")
def status_endpoint() -> dict:
    return get_status.local()


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=3600,
    memory=8192,
)
@modal.fastapi_endpoint(method="POST", label="sisa-train")
def train_endpoint(body: dict = {}) -> dict:
    return train_all_shards.local()


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=120,
    memory=8192,
)
@modal.fastapi_endpoint(method="POST", label="sisa-verify")
def verify_endpoint(body: dict) -> dict:
    return verify_unlearning.local(
        int(body["encounter_id"]),
        int(body["shard_id"]),
    )


# ── Local entrypoint for initial setup ────────────────────────────────────────
@app.local_entrypoint()
def main():
    """
    Upload the dataset to the Modal volume then kick off training.
    Run: modal run modal_backend.py
    """
    print("Uploading diabetic_data.csv to Modal volume...")
    try:
        with volume.batch_upload() as batch:
            batch.put_file("diabetic_data.csv", "/diabetic_data.csv")
        print("Upload complete. Starting training...")
    except FileExistsError:
        print("Dataset already exists in volume. Skipping upload. Starting training...")

    result = train_all_shards.remote()
    print("Training result:", result)


@app.function(
    image=image,
    volumes={MOUNT_PATH: volume},
    gpu="T4",
    timeout=120,
    memory=8192,
)
def verify_unlearning(encounter_id: int, shard_id: int) -> dict:
    """
    Loss-based Membership Inference Attack (MIA) to formally verify unlearning.

    Logic:
      - 'member_loss'  : avg loss of the retrained shard on records still IN it
                         (should be LOW — model learned these)
      - 'target_loss'  : loss of the retrained shard on the unlearned record
                         (should be HIGH — model should treat it as unseen)
      - 'holdout_loss' : avg loss on records from OTHER shards (never seen by this shard)
                         (baseline for "what an unseen record looks like")

    Verdict:
      target_loss ≈ holdout_loss  →  FORGOTTEN  
      target_loss ≈ member_loss   →  RETAINED   
    """
    import torch
    from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

    shard_dir = f"{MOUNT_PATH}/shard_{shard_id}"
    if not os.path.exists(f"{shard_dir}/config.json"):
        return {"status": "error", "message": f"Shard {shard_id} model not found."}

    # ── Load shard model ────────────────────────────────────────────────────────
    tokenizer = DistilBertTokenizerFast.from_pretrained(shard_dir)
    model = DistilBertForSequenceClassification.from_pretrained(shard_dir)
    model.eval()

    def get_loss(text: str, label: int) -> float:
        inputs = tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=MAX_LEN, padding="max_length"
        )
        label_tensor = torch.tensor([label])
        with torch.no_grad():
            loss = model(**inputs, labels=label_tensor).loss
        return loss.item()

    # ── Load full dataset ───────────────────────────────────────────────────────
    df_raw = pd.read_csv("/model_store/diabetic_data.csv", on_bad_lines="skip", low_memory=False)
    df_full = prepare_df(df_raw)

    # ── Load current index map (target_id is already removed from it) ──────────
    with open(f"{MOUNT_PATH}/index_map.json") as f:
        index_map = json.load(f)
    with open(f"{MOUNT_PATH}/shard_ids_map.json") as f:
        shard_ids_map = {int(k): v for k, v in json.load(f).items()}

    # ── Target record (still in original CSV, removed from index) ──────────────
    target_row = df_full[df_full["encounter_id"] == encounter_id]
    if target_row.empty:
        return {"status": "error", "message": "Record not found in original dataset."}
    target_text  = target_row.iloc[0]["text"]
    target_label = int(target_row.iloc[0]["label"])
    target_loss  = get_loss(target_text, target_label)

    # ── Member records: currently in this shard (sample up to 80) ──────────────
    member_ids = set(shard_ids_map.get(shard_id, []))
    member_df  = df_full[df_full["encounter_id"].isin(member_ids)].sample(
        n=min(80, len(member_ids)), random_state=42
    )
    member_losses = [get_loss(r["text"], int(r["label"])) for _, r in member_df.iterrows()]
    member_mean   = float(np.mean(member_losses)) if member_losses else 0.0
    member_std    = float(np.std(member_losses))  if member_losses else 0.0

    # ── Holdout records: records from OTHER shards (never seen by this shard) ───
    shard_all_ids = set(df_full[df_full["encounter_id"].isin(member_ids)]["encounter_id"])
    holdout_df = df_full[~df_full["encounter_id"].isin(shard_all_ids)].sample(
        n=min(80, len(df_full)), random_state=99
    )
    holdout_losses = [get_loss(r["text"], int(r["label"])) for _, r in holdout_df.iterrows()]
    holdout_mean   = float(np.mean(holdout_losses)) if holdout_losses else 0.0
    holdout_std    = float(np.std(holdout_losses))  if holdout_losses else 0.0

    # ── MIA verdict ─────────────────────────────────────────────────────────────
    dist_to_member  = abs(target_loss - member_mean)  / (member_std  + 1e-8)
    dist_to_holdout = abs(target_loss - holdout_mean) / (holdout_std + 1e-8)

    verdict = "FORGOTTEN" if dist_to_holdout < dist_to_member else "RETAINED"

    total_dist   = dist_to_member + dist_to_holdout + 1e-8
    forget_score = round(dist_to_member / total_dist, 4)

    return {
        "status":          "ok",
        "verdict":         verdict,
        "forget_score":    forget_score,
        "target_loss":     round(target_loss, 4),
        "member_mean":     round(member_mean, 4),
        "member_std":      round(member_std,  4),
        "holdout_mean":    round(holdout_mean, 4),
        "holdout_std":     round(holdout_std,  4),
        "dist_to_member":  round(dist_to_member,  4),
        "dist_to_holdout": round(dist_to_holdout, 4),
        "n_members":       len(member_losses),
        "n_holdout":       len(holdout_losses),
    }