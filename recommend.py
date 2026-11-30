# Dosya yolları için os, arama için faiss ve derin öğrenme için torch modüllerini içe aktarır.
import os
import faiss
import torch
import numpy as np
import pandas as pd
from transformers import CLIPModel, CLIPProcessor
from diffusers import AutoPipelineForText2Image

Data_directory = "data"
CLIP_Model_Name = "openai/clip-vit-base-patch32"
SD_Model_Name = "stabilityai/sd-turbo"

class ProductRetriever:
    def __init__(self, load_generator=True):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.df = pd.read_csv(os.path.join(Data_directory, "clean_styles.csv"))
        self.index = faiss.read_index(os.path.join(Data_directory, "faiss_index.index"))

        self.clip_model = CLIPModel.from_pretrained(CLIP_Model_Name).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(CLIP_Model_Name)
        self.clip_model.eval()

        self.sd_pipe = None
        if load_generator:
            self._load_sd_pipeline()

    def _load_sd_pipeline(self):
        if self.device == "cuda":
            self.sd_pipe = AutoPipelineForText2Image.from_pretrained(
                SD_Model_Name, torch_dtype=torch.float16, variant="fp16"
            ).to(self.device)
        else:
            self.sd_pipe = AutoPipelineForText2Image.from_pretrained(
                SD_Model_Name, torch_dtype=torch.float32
            ).to(self.device)

    def encode_text(self, text):
        inputs = self.clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            features = self.clip_model.get_text_features(**inputs)
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            features = features / features.norm(p=2, dim=-1, keepdim=True)
        return features.cpu().numpy()[0].astype("float32")

    def generate_reference_image(self, query, num_steps=4, seed=42):
        if self.sd_pipe is None:
            self._load_sd_pipeline()
        prompt = f"studio product photo of {query}, clean white background, centered, high quality fashion catalog"
        generator = torch.Generator(device=self.device).manual_seed(seed)
        image = self.sd_pipe(
            prompt=prompt,
            num_inference_steps=num_steps,
            guidance_scale=0.0,
            generator=generator,
        ).images[0]
        return image

    def search_text_only(self, query, top_k=5):
        v_text = self.encode_text(query)
        query_mat = np.ascontiguousarray(v_text.reshape(1, -1).astype("float32"))
        scores, indices = self.index.search(query_mat, top_k)
        results = self.df.iloc[indices[0]].copy()
        results["similarity"] = scores[0]
        return results

if __name__ == "__main__":
    retriever = ProductRetriever(load_generator=True)
    test_query = "black running sports shoes"

    gen_img = retriever.generate_reference_image(test_query)
    gen_img.save("generated_ref.png")
    print("Örnek görsel üretildi: generated_ref.png")

    res = retriever.search_text_only(test_query, top_k=5)
    print("\nText-Only Baseline Top-5 Sonuçları:")
    print(res[["id", "productDisplayName", "articleType", "baseColour", "similarity"]])