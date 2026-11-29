import numpy as np
import pandas as pd

Preset_personas = { # Test ve demo aşamalarında kullanılacak örnek sanal kullanıcı profillerini tanımlar.
    "Spor & Siyah": {"usage": "Sports", "baseColour": "Black"},
    "Günlük & Mavi": {"usage": "Casual",  "baseColour": "Blue"},
    "Klasik & Kahverengi": {"usage": "Formal", "baseColour": "Brown"},
    "Günlük & Beyaz": {"usage": "Casual", "baseColour": "White"},
}

def compute_user_vector(liked_indices, embeddings): # İlk girdi kullanıcının beğendiği ürünlerin satır numaraları 2. girdi tüm ürünlerin vektör matrisi. 
    if not liked_indices: # Kullanıcın beğendiği hiç ürün yoksa hata vermeden None döndürür yani kişileştirme uygulanmaz.
         return None
    selected_vecs = embeddings[liked_indices] # 44 bin satırlık dev matristen sadece kullanıcın beğendiği satırları çekmeyi sağlar. Örnek (10, 512)
    mean_vec = np.mean(selected_vecs, axis = 0) # Bu beğenilen ürünlerin sütun bazında ortalamasını alır ve matrisin tek bir vektöre inmesini sağlar. Örnek (512,)
    norm = np.linalg.norm(mean_vec) # Ortalama vektörün uzunluğunu (büyüklüğünü/ölçeğini) hesaplar.
    if norm == 0: # Eğer vektörler birbirini tamamen sıfırlayıp uzunluk 0 çıkarsa bir alt satırda sıfıra bölme hatası almamak için None döndürür.
         return None
    return (mean_vec / norm).astype("float32") # Ortalama vektörü kendi uzunluğuna bölerek boyunu tekrar tam 1 yapar.

def get_persona_indices(df, usage = None, colour = None, sample_size = 10, exclude_idx = None, seed = 42): # Bu fonksiyon katalog tablosundan belli bir tarza ve renge uyan rastgele ürünler seçip o sanal kullanıcının geçmiş beğenileri olarak döndürür.
    filtered = df.copy() # Orijinal df tablosunu bozmamak için üzerinde filtreleme yapacağımız bir kopyasını alır.
    if usage:
        filtered = filtered[filtered["usage"] == usage] # Tarz belirtilmişse tabloda yalnızca o tarza ait satırları bırakır.
    if colour:
        filtered = filtered[filtered["baseColour"] == colour] # Renk belirtilmişse kalan satırları bir de renge göre belirler.
    if exclude_idx is not None and exclude_idx in filtered.index:
        filtered = filtered.drop(index = exclude_idx) # Test aşamasında sistemden bulmasını istediğimiz hedef ürünü kullanıcının geçmiş beğenilerine koymamak için bu satırla tablodan çıkarırız.

    if len(filtered) == 0: # Belirtilen tarz ve renkte hiç ürün bulanamazsa boş liste döndürülmesini sağlar.
        return []
    n = min(sample_size, len(filtered)) # Filtreye uyan ne kadar ürün varsa mesela biz 10 istedik fakat uyan 6 ürün var 6'yı alır ki sample() fonksiyonu fazlasını isteyip hata vermesin.
    return filtered.sample(n = n, random_state = seed).index.tolist() # Kalan tablodan seed = 42 sabitiyle rastgele n satır çeker bu satırların indeks numaralarını alıp düz Python listesine çevirerek döndürür.

if __name__ == "__main__":
    df = pd.read_csv("data/clean_styles.csv") # Temizlenmiş ürün tablosunu yükler.
    embeddings = np.load("data/image_embeddings.npy") # Kaydettiğimiz CLIP vektör matrisini diskten okur.
    idxs = get_persona_indices(df, usage = "Sports", colour = "Black", sample_size = 10) # Siyah ve spor tarzında 10 rastgele ürün indeksini seçer.
    u_vec = compute_user_vector(idxs, embeddings) # Bu 10 ürünün vektör ortalamasını alıp tek bir 512 boyutlu normalize kullanıcı vektörü üretir.
    print(f"Örnek profil oluşturuldu | Ürün Sayısı: {len(idxs)} | Vektör boyutu: {u_vec.shape}") # Seçilen ürün sayısını ve çıkan vektörün şeklini (512,) terminale yazar.           