# SISA: Distributed Machine Unlearning Suite

A comprehensive framework implementing **SISA (Sharded, Isolated, Sliced, and Aggregated)** unlearning. This repository applies SISA to two medical workloads—**Chest X-Ray Classification** and **Clinical Patient Readmission**—enabling compliance with the "Right to be Forgotten" (GDPR/HIPAA) by retraining only the subset of models affected by unlearn requests.

---

## Directory Structure

The repository is organized by workload:

```
.
├── xray/                             # Chest X-Ray Classification SISA
│   ├── app_xray.py                   # Streamlit Frontend (Terminal CLI Style)
│   └── backend_xray.py               # Modal Serverless GPU Backend (SISA + Focal Loss)
├── readmission/                      # Clinical Readmission Tabular SISA
│   ├── streamlit_readmission.py      # Streamlit Frontend
│   └── backend_readdmission.py       # Modal Serverless Backend (Tabular MLP SISA)
├── local_resnet_training.py          # Local ResNet-18 Training & Cryptographic Setup
├── local_densenet_training.py        # Local DenseNet-121 Training & Benchmarking
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

---

## 1. DenseNet-121 Local Benchmark (`local_densenet_training.py`)

The original local benchmark evaluates SISA unlearning efficiency using a **DenseNet-121** model architecture.

* **Model Configuration**: Uses a pre-trained `densenet121` backbone adapted to predict 15 multi-label chest disease classes.
* **SISA Partitioning**:
  * Divides the training dataset into $S$ independent shards (default: 5) and further into $U$ slices per shard (default: 4).
  * Shards ensure data isolation (removing an image only requires retraining its specific shard).
  * Slices ensure incremental training (retraining starts from the slice before the removed image was introduced).
* **Threshold Calibration**:
  * Evaluates validation set performance to calculate the optimal decision threshold for each of the 15 classes.
  * Outputs the calculated thresholds as `classifier_thresholds.npy` to guide multi-label prediction boundaries.
* **Metrics**: Benchmarks the global accuracy vs. the unlearning execution time across progressive unlearn rounds.

---

## 2. ResNet-18 Local Training (`local_resnet_training.py`)

Designed to train a lighter **ResNet-18** classification model locally and initialize the required metadata mapping before cloud deployment.

* **Architecture**: A pre-trained `resnet18` backbone modified with a Dropout and Linear head predicting 15 labels. Weights are saved in a dictionary mapping structure (`net.conv1.weight`, etc.) to match the expected loader in the cloud backend.
* **Cryptographic Asset Generation**:
  * **`mapper.json`**: Automatically registers every training image filename to its assigned SISA shard and slice.
  * **`merkle_tree.json`**: Builds a secure Merkle tree using SHA-256 hashes of image contents salted with unique random keys. This tree serves as cryptographic proof that the dataset has been altered post-unlearning.
* **Calibration**: Computes validation set predictions and saves label decision boundaries to `classifier_thresholds.npy`.
* **SISA State Save**: Checkpoints are formatted as PyTorch state dictionaries containing the model state, optimizer state, and epoch counters.

---

## 3. Serverless X-Ray Backend & CLI Frontend (`xray/`)

* **Modal GPU Backend (`xray/backend_xray.py`)**:
  * Orchestrated on Modal using GPU-accelerated serverless workers.
  * Implements **Focal Loss with Logits** (`FocalLossWithLogits`) inside the slice retraining loop to handle class imbalance dynamically (calculating class $\alpha$ weights with a fallback default of `0.25`).
  * Features three endpoints: `/classify_endpoint` (inference), `/unlearn_endpoint` (SISA slice retraining), and `/accuracy_endpoint` (validation).
* **Terminal CLI Frontend (`xray/app_xray.py`)**:
  * Streamlit application featuring a retro-styled phosphor green CRT theme.
  * Displays real-time Merkle Root before/after transitions, visual SISA shard retrain grids, and custom ASCII progress bars.

---

## 4. Patient Readmission Tabular SISA (`readmission/`)

Applies SISA machine unlearning to tabular electronic health records (EHR) predicting diabetic patient readmission.

* **MLP Model**: Uses a PyTorch Multi-Layer Perceptron (MLP) trained on processed patient features.
* **Tabular Unlearning**: Patient records (`encounter_id`) are erased by locating their shard/slice, stripping them from the training source CSV, and retraining the sub-networks.
* **Verification**: Shows the corresponding Merkle tree update and registers confidence changes in classification.

---

## Setup and Deployment

### 1. Requirements
Install the local Python packages:
```bash
pip install -r requirements.txt
```

### 2. Run Local Training & Pre-calculation
Prepare checkpoints and cryptographic mapping logs:
```bash
python local_resnet_training.py --epochs 5 --shards 5 --slices 4
```

### 3. Deploy Modal Backend
Deploy your preferred backend (e.g. X-Ray SISA):
```bash
modal deploy xray/backend_xray.py
```

### 4. Run Streamlit Client
Start the Streamlit dashboard locally:
```bash
streamlit run xray/app_xray.py
```
*(Ensure `.streamlit/secrets.toml` is configured with the deployed Modal endpoint URLs).*
