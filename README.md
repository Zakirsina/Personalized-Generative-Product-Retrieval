# Personalized Generative Product Retrieval

A fashion product search and recommendation project built with **SD-Turbo**, **CLIP (ViT-B/32)**, and **FAISS**. It searches across 44,419 real e-commerce products by combining natural language queries, generated reference images, and a user's past likes.

The main idea is simple: text-only search can miss visual style details, while pure image generation creates products that don't actually exist in a store. Here, the system generates a reference image from the prompt, blends it with the user's style profile in CLIP space, and retrieves the closest real items from the catalog.

## How It Works

1. Takes a text query (e.g., `"black running sports shoes"`) and generates a clean studio-style reference image using `stabilityai/sd-turbo`.
2. Extracts L2-normalized 512-d embeddings for catalog images, generated references, and text queries using `openai/clip-vit-base-patch32`.
3. Builds a user style vector by averaging the embeddings of their liked items (then re-normalizing) and mixes it with the query vector using a weight parameter $\alpha$:

$$v_{\text{final}} = \frac{(1 - \alpha)\,v_{\text{query}} + \alpha\,v_{\text{user}}}{\Vert{}(1 - \alpha)\,v_{\text{query}} + \alpha\,v_{\text{user}}\Vert{}_2}$$

4. Searches a `faiss.IndexFlatIP` index to return the top-K closest real products (since all vectors are L2-normalized, inner product equals cosine similarity).

## Files

- `clean_data.py` — Checks that each product in `styles.csv` has a matching image file, drops rows with missing metadata, and saves `data/clean_styles.csv`.
- `extract_and_index.py` — Extracts CLIP image embeddings in batches of 64 and builds `data/image_embeddings.npy` and `data/faiss_index.index`.
- `user_profile.py` — Helper functions for sampling preset user personas and calculating normalized user style vectors.
- `recommend.py` — Main `ProductRetriever` class supporting four modes (`text_only`, `generative`, `personalized_text`, `full`), vector fusion, and excluding already-liked items.
- `evaluate.py` — Runs the 4-way ablation test and $\alpha$ sweep on 100 sampled items (`seed=42`), saving CSV results and Matplotlib plots under `results/`.
- `app.py` — Streamlit web demo where you can switch modes, adjust $\alpha$, pick a persona or custom likes, and browse results.

## Dataset

This project uses the **Fashion Product Images (Small)** dataset from Kaggle. After downloading, put `styles.csv` and the `images/` folder inside `data/`:

```text
data/
├── styles.csv
└── images/
    ├── 1163.jpg
    └── ...
```

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install the CUDA version of PyTorch matching your setup so CLIP extraction and SD-Turbo run much faster.

## Running the Project

First, clean the dataset and build the FAISS index (only needs to be done once):

```bash
python clean_data.py
python extract_and_index.py
```

Quick test of all four retrieval modes from the terminal:

```bash
python recommend.py
```

Run the ablation study and $\alpha$ sweep (outputs are saved to `results/`):

```bash
python evaluate.py
```

Start the Streamlit demo:

```bash
streamlit run app.py
```

## Baseline Results

Initial benchmark for the **Text-Only Baseline** ($\alpha = 0$, $N = 100$, `seed = 42`):

| Metric | Score |
| --- | --- |
| Precision@5 | 0.6440 |
| Precision@10 | 0.6580 |
| Recall@10 | 0.0130 |
| MRR@10 | 0.7885 |

*(Full 4-way ablation results and plots will be added here after running `evaluate.py`.)*

## Author

Zakir Sina Ercoşkun — Atatürk University, Artificial Intelligence and Data Engineering