import numpy as np
from tqdm import tqdm
from recommend import ProductRetriever

def is_relevant(candidate_row, target_row):
    same_type = candidate_row["articleType"] == target_row["articleType"]
    same_attr = (
        candidate_row["baseColour"] == target_row["baseColour"]
        or candidate_row["usage"] == target_row["usage"]
    )
    return same_type and same_attr

def run_baseline_evaluation(num_samples = 100, top_k = 10, seed = 42):
    retriever = ProductRetriever(load_generator = False)
    df = retriever.df
    test_df = df.sample(n = num_samples, random_state = seed)

    precision_5, precision_10, recall_10, mrr_10 = [], [], [], []

    for _, target in tqdm(test_df.iterrows(), total = num_samples, desc = "Baseline Testi"):
        query = f"{target['baseColour']} {target['articleType']}"
        results = retriever.search_text_only(query, top_k = top_k)

        total_relevant = len(
            df[
                (df["articleType"] == target["articleType"])
                & ((df["baseColour"] == target["baseColour"]) | (df["usage"] == target["usage"]))
            ]
        )

        hits = [is_relevant(row, target) for _, row in results.iterrows()]

        precision_5.append(sum(hits[:5]) / 5)
        precision_10.append(sum(hits) / top_k)
        recall_10.append(sum(hits) / total_relevant if total_relevant > 0 else 0.0)
        mrr_10.append(next((1.0 / (rank + 1) for rank, h in enumerate(hits) if h), 0.0))

    print(f"\n=== TEXT-ONLY BASELINE SONUÇLARI (N={num_samples}) ===")
    print(f"Precision@5:  {np.mean(precision_5):.4f}")
    print(f"Precision@10: {np.mean(precision_10):.4f}")
    print(f"Recall@10:    {np.mean(recall_10):.4f}")
    print(f"MRR@10:       {np.mean(mrr_10):.4f}")

if __name__ == "__main__":
    run_baseline_evaluation(num_samples = 100, top_k = 10)