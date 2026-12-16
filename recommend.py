import os # Dosya ve klasör yollarını işletim sistemine uygun şekilde birleştirmek için kullanılır.
import faiss # Binlerce ürün vektörü arasında milisaniyeler içinde en yakın komşu (benzerlik) araması yapan indeks yapısını okumak için kullanılır.
import numpy as np # Vektör matrislerini yüklemek, ortalama almak ve L2 normalizasyonu hesaplamak için kullanılır.
import pandas as pd # Temizlenmiş ürün kataloğunu tablo olarak okumak ve filtrelemek için kullanılır.
import torch # PyTorch derin öğrenme kütüphanesini ve GPU (CUDA) kontrolünü içeri aktarır.
from PIL import Image # Üretilen veya dışarıdan verilen görselleri RGB formatında işlemek için kullanılır.
from diffusers import AutoPipelineForText2Image # Metinden hızlı şekilde referans ürün fotoğrafı üretecek Stable Diffusion (SD-Turbo) modelini içe aktarır.
from transformers import CLIPModel, CLIPProcessor # Hem metin sorgularını hem de görselleri aynı 512 boyutlu vektör uzayına çevirecek CLIP modelini ve ön işleyicisini içe aktarır.

DATA_DIR = "data" # Temizlenmiş CSV, vektör matrisi ve FAISS indeksinin bulunduğu klasör adı.
CLIP_MODEL_ID = "openai/clip-vit-base-patch32" # Hugging Face üzerinden yüklenecek standart CLIP modelinin adını tutar (512 boyutlu vektör üretir).
SD_MODEL_ID = "stabilityai/sd-turbo" # Düşük gecikmeyle (1-2 adımda) görsel üretebilen hızlandırılmış Stable Diffusion modelinin adını tutar.

PRESET_PERSONAS = { # Testlerde ve arayüzde kullanılacak hazır sanal kullanıcı profillerini (kullanım tarzı, ana renk) tutar.
    "Sports & Black": ("Sports", "Black"),
    "Casual & Blue": ("Casual", "Blue"),
    "Formal & Brown": ("Formal", "Brown"),
    "Casual & White": ("Casual", "White"),
}


def compute_user_vector(embeddings: np.ndarray, liked_indices: list[int]): # Kullanıcının beğendiği ürünlerin vektörlerinden tek bir tarz merkezi (centroid) vektörü hesaplar.
    if not liked_indices: # Kullanıcının beğendiği hiç ürün yoksa boş (None) döndürür.
        return None
    user_vec = embeddings[liked_indices].mean(axis=0).astype(np.float32) # Beğenilen ürünlerin 512 boyutlu vektörlerini matristen seçip sütun bazında aritmetik ortalamasını alır.
    norm = np.linalg.norm(user_vec) # Ortalaması alınan vektörün yeni uzunluğunu (Öklid normunu) hesaplar.
    if norm == 0: # Vektörler birbirini sıfırladıysa sıfıra bölme hatası almamak için None döndürür.
        return None
    return (user_vec / norm).astype(np.float32) # Ortalama alınca uzunluğu 1'in altına düşen kullanıcı vektörünü tekrar L2 normalize edip birim vektör haline getirir.


def get_persona_indices( # Belirtilen tarz ve renk özelliklerine göre katalogdan rastgele ama tekrarlanabilir örnek ürün indeksleri seçer.
    df: pd.DataFrame,
    usage: str = None,
    base_colour: str = None,
    n: int = 10,
    exclude_idx: int = None,
    random_state: int = 42,
) -> list[int]:
    subset = df.copy() # Orijinal katalog tablosunun yanlışlıkla değişmesini önlemek için bir kopyası üzerinde çalışır.
    if exclude_idx is not None and exclude_idx in subset.index: # Değerlendirme aşamasında veri sızıntısı (data leakage) olmaması için test edilen hedef ürünü havuzdan çıkarır.
        subset = subset.drop(index=exclude_idx)

    filtered = subset # Filtreleme işlemini kopya tablo üzerinden başlatır.
    if usage is not None: # Kullanım tarzı (Sports, Casual vb.) belirtildiyse tabloyu buna göre daraltır.
        filtered = filtered[filtered["usage"] == usage]
    if base_colour is not None: # Ana renk belirtildiyse tabloyu renge göre de daraltır.
        filtered = filtered[filtered["baseColour"] == base_colour]

    # Nadir kombinasyonlarda boş kalırsa yalnızca renk veya kullanıma düşer
    if len(filtered) == 0 and base_colour is not None: # Tarz ve renk birlikte hiç ürün döndürmezse sadece renge göre filtreleyerek boş profil oluşmasını engeller.
        filtered = subset[subset["baseColour"] == base_colour]
    if len(filtered) == 0 and usage is not None: # Hâlâ ürün yoksa sadece kullanım tarzına göre filtrelemeye düşer.
        filtered = subset[subset["usage"] == usage]
    if len(filtered) == 0: # Hiç eşleşen ürün bulunamazsa boş liste döndürür.
        return []

    sample_n = min(n, len(filtered)) # İstenen ürün sayısı filtrelenen kümeden büyükse hata çıkmaması için mevcut ürün sayısıyla sınırlar.
    return filtered.sample(n=sample_n, random_state=random_state).index.tolist() # Sabit seed ile deterministik örnekleme yapar ve orijinal 44 binlik satır indekslerini bozmadan liste olarak döndürür.


class ProductRetriever: # Tüm arama, görsel üretme, vektör birleştirme ve FAISS sorgulama işlemlerini tek çatı altında toplayan ana sınıf.
    def __init__(self, data_dir: str = DATA_DIR, load_generator: bool = True): # Katalog verilerini, FAISS indeksini ve yapay zeka modellerini başlatır.
        self.data_dir = data_dir # Veri dosyalarının okunacağı klasör yolunu saklar.
        self.device = "cuda" if torch.cuda.is_available() else "cpu" # Bilgisayarda CUDA destekli ekran kartı varsa cuda, yoksa cpu seçer.

        self.df = pd.read_csv(os.path.join(data_dir, "clean_styles.csv")) # Temizlenmiş ve indeksle hizalanmış ürün tablosunu yükler.
        self.embeddings = np.load(os.path.join(data_dir, "image_embeddings.npy")).astype(np.float32) # Daha önce çıkarılmış tüm ürün vektörlerini float32 formatında belleğe alır.
        self.index = faiss.read_index(os.path.join(data_dir, "faiss_index.index")) # Diske kaydedilmiş hazır FAISS arama indeksini belleğe yükler.

        self.clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID) # Metinleri ve görselleri CLIP modelinin anlayacağı tensör formatına çevirecek ön işleyiciyi yükler.
        self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(self.device) # CLIP modelini yükler ve seçilen cihaza (GPU/CPU) taşır.
        self.clip_model.eval() # Modeli değerlendirme (eval) moduna alarak dropout gibi rastgelelikleri kapatır, tutarlı vektörler üretilmesini sağlar.

        self.pipe = None # SD-Turbo modeli başlangıçta boş tutulur; sadece gerekirse belleğe yüklenir.
        if load_generator: # Sadece metin testi yapılacaksa boşuna VRAM harcamamak için görsel üreticiyi isteğe bağlı yükler.
            self._load_sd_turbo()

    def _load_sd_turbo(self): # SD-Turbo görsel üretim modelini ekran kartına uygun hassasiyetle yükler.
        if self.pipe is not None: # Model zaten yüklüyse tekrar yükleyip zaman ve bellek kaybetmez.
            return
        dtype = torch.float16 if self.device == "cuda" else torch.float32 # Ekran kartında VRAM tasarrufu ve hız için float16, işlemcide uyumluluk için float32 kullanır.
        self.pipe = AutoPipelineForText2Image.from_pretrained( # SD-Turbo ağırlıklarını indirir/yükler ve seçilen cihaza taşır.
            SD_MODEL_ID,
            torch_dtype=dtype,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True) # Her görsel üretiminde terminalin gereksiz ilerleme çubuklarıyla dolmasını engeller.

    @staticmethod
    def _extract_tensor(features): # Farklı transformers sürümlerinde CLIP çıktısı doğrudan tensör yerine nesne dönerse içindeki asıl vektör tensörünü çıkarır.
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return features

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray: # Verilen vektörü kendi uzunluğuna bölerek boyunu 1'e eşitler (FAISS iç çarpımının tam kosinüs benzerliği vermesi için şart).
        vec = vec.astype(np.float32) # FAISS'in zorunlu tuttuğu float32 veri tipine çevirir.
        norm = np.linalg.norm(vec) # Vektörün uzunluğunu hesaplar.
        if norm == 0: # Sıfır vektörü gelirse bölme hatasını önlemek için olduğu gibi döndürür.
            return vec
        return (vec / norm).astype(np.float32) # Birim vektör haline getirilmiş float32 dizisini döndürür.

    def encode_text(self, text: str) -> np.ndarray: # Kullanıcının yazdığı metin sorgusunu CLIP ile 512 boyutlu normalize vektöre çevirir.
        inputs = self.clip_processor( # Metni token'lara ayırıp CLIP'in kabul edeceği PyTorch tensörüne dönüştürür ve cihaza taşır.
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)
        with torch.no_grad(): # Eğitim yapmadığımız için gradyan hesaplamasını kapatıp bellekten tasarruf eder ve hızı artırır.
            features = self.clip_model.get_text_features(**inputs) # Metni CLIP metin kodlayıcısından geçirip 512 boyutlu özellik vektörünü çıkarır.
            features = self._extract_tensor(features) # Sürüm uyumluluğu için çıktıdan ham tensörü ayıklar.
        vec = features.cpu().numpy()[0] # Tensörü GPU'dan RAM'e alıp tek boyutlu NumPy dizisine çevirir.
        return self._l2_normalize(vec) # Kosinüs benzerliği aramasına hazır olması için L2 normalize edip döndürür.

    def encode_image(self, image: Image.Image) -> np.ndarray: # SD-Turbo ile üretilen (veya dışarıdan verilen) görseli CLIP ile 512 boyutlu vektöre çevirir.
        rgb_image = image.convert("RGB") # Kanal uyuşmazlığı hatası çıkmaması için görseli kesin olarak 3 kanallı RGB formatına dönüştürür.
        inputs = self.clip_processor(images=rgb_image, return_tensors="pt").to(self.device) # Görseli 224x224 boyutuna ve CLIP'in beklediği piksel aralığına sokup cihaza taşır.
        with torch.no_grad(): # Gradyan grafiği tutmadan sadece çıkarım (inference) yapar.
            features = self.clip_model.get_image_features(**inputs) # Görseli CLIP görüntü kodlayıcısından geçirip 512 boyutlu vektörünü çıkarır.
            features = self._extract_tensor(features) # Çıktı nesne olarak döndüyse içindeki vektör tensörünü alır.
        vec = features.cpu().numpy()[0] # Vektörü CPU'ya taşıyıp NumPy dizisine çevirir.
        return self._l2_normalize(vec) # Birim vektör haline getirip döndürür.

    def generate_image( # Kullanıcının metin açıklamasından SD-Turbo kullanarak beyaz stüdyo arka planlı referans ürün görseli üretir.
        self,
        prompt: str,
        num_inference_steps: int = 2,
        seed: int = 42,
        add_studio_prompt: bool = True,
    ) -> Image.Image:
        self._load_sd_turbo() # Eğer model başta yüklenmediyse ilk çağrıda otomatik olarak belleğe yükler.
        full_prompt = ( # Katalog fotoğrafları beyaz stüdyo arka planlı olduğu için arka plan gürültüsünü azaltacak yönlendirmeyi prompt sonuna ekler.
            f"{prompt}, isolated on pure white studio background, e-commerce product photography"
            if add_studio_prompt
            else prompt
        )
        generator = torch.Generator(device=self.device).manual_seed(seed) # Aynı sorguda her seferinde aynı görseli üretebilmek için sabit rastgelelik tohumu (seed) ayarlar.
        image = self.pipe( # SD-Turbo modelini 2 adımda çalıştırır (Turbo modellerinde guidance_scale=0.0 olması gerekir).
            prompt=full_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=0.0,
            generator=generator,
        ).images[0]
        return image # Üretilen PIL görselini döndürür.

    def fuse_vectors( # Sorgu vektörü ile kullanıcının tarz vektörünü alpha ağırlığına göre doğrusal olarak harmanlar (kişiselleştirme adımı).
        self,
        query_vec: np.ndarray,
        user_vec: np.ndarray = None,
        alpha: float = 0.0,
    ) -> np.ndarray:
        if user_vec is None or alpha <= 0.0: # Kullanıcı profili yoksa veya alpha 0 ise kişiselleştirme yapmadan doğrudan sorgu vektörünü döndürür.
            return self._l2_normalize(query_vec)
        alpha = float(np.clip(alpha, 0.0, 1.0)) # Ağırlık değerinin kesin olarak 0 ile 1 arasında kalmasını garanti altına alır.
        fused = (1.0 - alpha) * query_vec + alpha * user_vec # Anlık arama niyetiyle uzun vadeli kullanıcı tarzını konveks kombinasyonla birleştirir.
        return self._l2_normalize(fused) # Birleştirme sonrası vektör uzunluğu bozulacağı için tekrar L2 normalize ederek birim küreye oturtur.

    def search_by_vector( # Hazırlanan 512 boyutlu final vektörüyle FAISS indeksinde arama yapıp en benzer Top-K gerçek ürünü döndürür.
        self,
        vector: np.ndarray,
        top_k: int = 10,
        exclude_indices: list[int] = None,
    ) -> pd.DataFrame:
        query = self._l2_normalize(vector).reshape(1, -1) # FAISS aramasının beklediği (1, 512) matris boyutuna getirir.
        exclude_set = set(exclude_indices) if exclude_indices else set() # Kullanıcının zaten beğendiği ürünlerin tekrar önerilmemesi için hariç tutulacakları küme yapar.
        fetch_k = min(top_k + len(exclude_set), len(self.df)) # Hariç tutulanlar elendikten sonra elimizde hâlâ tam top_k ürün kalması için fazladan aday çeker.

        scores, indices = self.index.search(query, fetch_k) # FAISS üzerinde tam kosinüs benzerliği aramasını milisaniyeler içinde gerçekleştirir.

        valid_indices = [] # Filtreden geçen geçerli ürünlerin satır indekslerini tutar.
        valid_scores = [] # Geçerli ürünlerin kosinüs benzerlik skorlarını tutar.
        for idx, score in zip(indices[0], scores[0]): # FAISS'ten dönen adayları en yüksek skordan en düşüğe doğru tek tek kontrol eder.
            if idx == -1 or int(idx) in exclude_set: # Geçersiz indeksleri veya hariç tutulması istenen ürünleri atlar.
                continue
            valid_indices.append(int(idx)) # Geçerli ürün indeksini listeye ekler.
            valid_scores.append(float(score)) # Ürünün benzerlik skorunu listeye ekler.
            if len(valid_indices) == top_k: # İstenen top_k sayısına ulaşınca döngüyü sonlandırır.
                break

        results = self.df.iloc[valid_indices].copy() # Bulunan indeksleri kullanarak clean_styles.csv tablosundan ilgili ürün bilgilerini çeker.
        results["similarity"] = valid_scores # Benzerlik skorlarını yeni bir sütun olarak sonuç tablosuna ekler.
        return results

    def search_text_only(self, query: str, top_k: int = 10) -> pd.DataFrame: # Sadece CLIP metin vektörüyle doğrudan temel (baseline) arama yapmak için kısa yol fonksiyonu.
        text_vec = self.encode_text(query) # Metin sorgusunu vektöre çevirir.
        return self.search_by_vector(text_vec, top_k=top_k) # Kişiselleştirme olmadan FAISS'te aratıp sonuçları döndürür.

    def recommend( # Projedeki 4 farklı ablasyon modunu (text_only, generative, personalized_text, full) tek fonksiyon üzerinden çalıştırır.
        self,
        prompt: str,
        mode: str = "full",
        user_vec: np.ndarray = None,
        alpha: float = 0.3,
        top_k: int = 5,
        seed: int = 42,
        exclude_indices: list[int] = None,
    ):
        """
        mode secenekleri:
        - "text_only"         : Sadece CLIP metin aramasi (alpha = 0)
        - "generative"        : SD-Turbo gorsel uretimi + CLIP gorsel aramasi (alpha = 0)
        - "personalized_text" : CLIP metin + kullanici vektoru fuzyonu (alpha > 0)
        - "full"              : SD-Turbo gorseli + kullanici vektoru fuzyonu (alpha > 0)
        """
        generated_image = None # Metin tabanlı modlarda üretilen görsel olmayacağı için başlangıçta None atanır.

        if mode in ("generative", "full"): # Üretken modlardan biri seçildiyse önce SD-Turbo ile referans görsel üretip onun CLIP vektörünü çıkarır.
            generated_image = self.generate_image(prompt, seed=seed)
            query_vec = self.encode_image(generated_image)
        else: # Metin modlarında doğrudan metin sorgusunun CLIP vektörünü çıkarır.
            query_vec = self.encode_text(prompt)

        effective_alpha = alpha if mode in ("personalized_text", "full") else 0.0 # Sadece kişiselleştirilmiş modlarda alpha ağırlığını devreye sokar, diğerlerinde 0 bırakır.
        final_vec = self.fuse_vectors(query_vec, user_vec=user_vec, alpha=effective_alpha) # Sorgu vektörü ile kullanıcı profil vektörünü birleştirip normalize eder.
        results = self.search_by_vector(final_vec, top_k=top_k, exclude_indices=exclude_indices) # Final vektörle FAISS kataloğunda arama yapıp en yakın gerçek ürünleri getirir.
        return results, generated_image # Hem önerilen ürün tablosunu hem de (varsa) üretilen referans görseli birlikte döndürür.


if __name__ == "__main__": # Dosya doğrudan terminalden çalıştırıldığında 4 modun tamamını örnek bir sorguyla test eder.
    retriever = ProductRetriever(load_generator=True) # Tüm modelleri ve FAISS indeksini yükleyerek arama motorunu başlatır.
    liked = get_persona_indices(retriever.df, usage="Sports", base_colour="Black", n=10, random_state=42) # Test için "Sports & Black" personasından 10 örnek ürün seçer.
    user_vec = compute_user_vector(retriever.embeddings, liked) # Seçilen 10 ürünün vektör ortalamasından kullanıcı tarz vektörünü oluşturur.

    prompt = "black running sports shoes" # Test için kullanılacak örnek doğal dil ürün sorgusu.
    for mode in ["text_only", "generative", "personalized_text", "full"]: # Dört farklı arama modunu sırayla çalıştırıp sonuçları karşılaştırır.
        res, gen_img = retriever.recommend(prompt, mode=mode, user_vec=user_vec, alpha=0.3, top_k=5) # İlgili modda Top-5 gerçek katalog ürününü getirir.
        if gen_img is not None and mode == "full": # Full modelde SD-Turbo'nun ürettiği referans görseli kontrol etmek için diske kaydeder.
            gen_img.save("generated_ref.png")
        print(f"\n=== MODE: {mode} ===") # Hangi modun çıktısının yazdırıldığını terminale başlık olarak basar.
        print(res[["id", "productDisplayName", "articleType", "baseColour", "similarity"]]) # Önerilen ürünlerin temel bilgilerini ve kosinüs benzerlik skorlarını terminale yazdırır.