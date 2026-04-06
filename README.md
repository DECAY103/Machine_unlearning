# SISA: Machine Unlearning Console

A full-stack AI platform for selectively removing data from trained models using the **SISA (Sharded, Isolated, Sliced, and Aggregated)** framework. The system is applied to **chest X-ray classification**, enabling compliance with the “right to be forgotten” while preserving overall model performance.

## Overview

Conventional retraining is computationally expensive. This system implements SISA by partitioning the dataset into independent shards and slices. When an unlearning request occurs, only the affected shard slices are retrained, significantly reducing compute overhead.

### Key Features

- **Selective Unlearning**  
  Remove specific image IDs and validate removal using a *Forget Score* (mean confidence drop).

- **Ensemble Classification**  
  Perform real-time inference using an ensemble of ResNet-18 models.

- **Batch Evaluation**  
  Evaluate accuracy across datasets to ensure global performance stability after unlearning.

- **Proof of Unlearning**  
  Uses Merkle root hash updates to verify that data has been removed.

## Technical Architecture

The system is divided into a frontend interface and a GPU-based backend:

- **Frontend**: Streamlit-based UI with custom styling and animations
- **Backend**: Modal-powered services running on T4 GPUs
- **Frameworks**: PyTorch, Torchvision, Diffusers, Scikit-learn

### SISA Configuration

Defined in `backend_1.py`:

- Shards: 5
- Slices per shard: 4
- Model: ResNet-18 (classification), UNet2D (diffusion verification)

## Forget Score

The Forget Score measures how effectively the model has unlearned specific data:

$$
\text{Forget Score} = \frac{1}{N} \sum_{i=1}^{N} \left(C_{\text{before}} - C_{\text{after}}\right)
$$

- `C`: confidence of the ground-truth label
- A score greater than **10 percentage points** typically indicates successful unlearning

## Setup and Deployment

### Backend (Modal)

1. Create an account on Modal.
2. Run:

```bash
modal deploy backend_1.py
````

This generates three endpoints:

* `classify`
* `unlearn`
* `accuracy`

### Frontend (Streamlit)

1. Push the repository to GitHub.
2. Connect it to Streamlit Community Cloud.
3. Add the following in the Secrets configuration:

```toml
CLASSIFY_URL = "your_modal_classify_url"
UNLEARN_URL = "your_modal_unlearn_url"
ACCURACY_URL = "your_modal_accuracy_url"
```

## Repository Structure

* `app.py` — Streamlit dashboard logic
* `backend_1.py` — SISA pipeline and Modal endpoints
* `requirements.txt` — UI dependencies
* `.streamlit/config.toml` — theme configuration

Created as part of an ethical AI research effort focused on data privacy and machine unlearning.


#  Ethical AI: SISA Console

A high-trust, distributed machine learning dashboard implementing the **SISA (Sharded, Isolated, Sliced, and Aggregated)** framework. This system allows for strict compliance with the "Right to be Forgotten" (e.g., GDPR, HIPAA) by enabling targeted machine unlearning on healthcare datasets without retraining the entire model from scratch.

# Key Features

* **Secure Unlearning Protocol:** Completely purges specific patient records (`encounter_id`) from the trained neural network ensemble in seconds.
* **Empirical Verification:** Proves data deletion visually by displaying real-time Merkle Root hash updates and tracking the drop in predictive confidence for the unlearned record.
* **Diagnostic Analysis:** A clinical entry form to run real-time inference against the aggregated SISA model cluster.
* **System Database Explorer:** An interactive tabular explorer to browse active patient records and select targets for unlearning.
* **Serverless GPU Backend:** Powered by Modal, allowing for massively parallelized training and instantaneous API endpoints for inference and unlearning.

# Architecture

This project is split into a decoupled frontend and backend:

1.  **The Frontend (`app.py`):** Built with **Streamlit**. Features a custom-styled, dark-mode cyberpunk/enterprise interface. It handles user inputs, renders empirical proofs, and communicates with the backend via REST.
2.  **The Backend (`modal_tabular_sisa.py`):** Built with **Modal** and **PyTorch**. It manages a shared volume for the dataset, tracks the Merkle tree, handles the SISA distributed training logic, and serves the Fastapi endpoints.

# Prerequisites

Before you begin, ensure you have the following installed:
* Python 3.9+
* A [Modal](https://modal.com/) account (for serverless GPU execution).
* A `diabetic_data.csv` dataset placed in the root of your project directory.

# Installation & Deployment

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd sisa-project
