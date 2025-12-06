# RecSys 01 – Two‑Tower Retrieval (Dual Encoder Model)

This project demonstrates a **production‑grade two‑tower (dual encoder) recommendation model**, a common architecture used in large‑scale retrieval systems such as YouTube, TikTok, Instagram, Amazon, and Google Play.

## 📂 Dataset Used (Netflix Prize — Kaggle)

This project uses the **Netflix Prize dataset**, publicly available on Kaggle:

➡️ https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data

To train the two‑tower model on real interactions:

1. Download the dataset from Kaggle  
2. Extract it and place the following files into:

```
data/raw/netflix/
```

Required files:
- `combined_data_1.txt`
- `combined_data_2.txt`
- `combined_data_3.txt`
- `combined_data_4.txt`

Optional but useful:
- `movie_titles.csv` (for mapping item IDs to titles)

After placing the files, run:

```
python -m recsys_two_tower.data.netflix_to_interactions
python -m recsys_two_tower.train_netflix
```

This converts the Netflix text format into a clean interactions CSV and trains a two‑tower retrieval model over it.

---

## Architecture Overview

Below is a simple visual of the two‑tower structure:

```
           User Features                        Item Features
        (history, metadata)                 (title, category, tags)
                 │                                   │
        ┌────────▼────────┐                 ┌────────▼────────┐
        │   User Tower    │                 │   Item Tower    │
        │ (MLP / Encoder) │                 │ (MLP / Encoder) │
        └────────┬────────┘                 └────────┬────────┘
                 │                                   │
         User Embedding (u)                    Item Embedding (v)
                 └──────────────┬───────────────┘
                                │
                       Dot‑Product Score
                                │
                                ▼
                       Relevance Prediction
```

---

## 🧩 Project Structure

```
recsys-01-two-tower/
│
├── config/
│   └── config.yaml          # Model + training hyperparameters
│
├── data/
│   ├── raw/                 # Input data (or synthetic dev data)
│   ├── processed/           # Feature‑engineered or cleaned data
│   └── models/              # Saved model weights
│
├── notebooks/               # EDA, prototyping
│
├── src/recsys_two_tower/
│   ├── data/                # Dataset + dataloader logic
│   ├── models/              # Two‑tower implementation
│   ├── train.py             # Training loop
│   └── config.py            # Config loader
│
└── tests/                   # Pytest suite
```

---

## How It Works

### 1. User & Item Towers  
Each tower is an independent neural network (MLP), mapping raw features into a **shared embedding space**.

### 2. Scoring  
Relevance is computed as:

```
score = dot(user_embedding, item_embedding)
```

This makes the architecture extremely fast for large‑scale retrieval and compatible with FAISS or ScaNN.

### 3. Training Objective  
For the demo, we train with **BCEWithLogitsLoss**, using synthetic labels based on user–item similarity.  
In a real system, labels come from clicks, watch time, purchases, dwell time, etc.

---

## 🛠️ Running Locally

### Install dependencies

```
pip install -r requirements.txt
```

### Run tests

```
pytest
```

### Train the model

```
python -m recsys_two_tower.train
```

This performs:

- synthetic dataset creation  
- training for 1 epoch  
- saving weights to `data/models/two_tower_demo.pt`

---

## Model Outputs

After training, you’ll find:

```
data/models/two_tower_demo.pt
```

This file contains user/item tower weights and can be used for:

- ANN retrieval
- similarity search
- candidate generation in a full ranking pipeline

---

## Next Steps

Future enhancements:

- Add **FAISS index** for real retrieval
- Add **FastAPI service** for real‑time recommendation
- Add **negative sampling** for better metric learning
- Extend to **Transformer‑based user tower** for next‑item prediction
- Integrate **MLflow** for experiment tracking

