import os # Sonuç klasörünü oluşturmak ve dosya yollarını işletim sistemine uygun birleştirmek için kullanılır.
import matplotlib.pyplot as plt # Ablasyon ve alpha duyarlılık sonuçlarını rapora eklenecek PNG grafiklerine dönüştürmek için kullanılır.
import numpy as np # Test edilen 100 örneğin metrik ortalamalarını ve grafik eksen konumlarını hesaplamak için kullanılır.
import pandas as pd # Sonuçları düzenli tablo haline getirip CSV dosyası olarak diske kaydetmek için kullanılır.
from tqdm import tqdm # 100 ürün için sorgu ve görsel üretimi yapılırken terminalde canlı ilerleme çubuğu göstermek için kullanılır.

from recommend import ProductRetriever, compute_user_vector, get_persona_indices # Yazdığımız arama motoru sınıfını ve kullanıcı tarz vektörü yardımcı fonksiyonlarını içe aktarır.

RESULTS_DIR = "results" # Çıkan CSV tablolarının ve PNG grafiklerinin kaydedileceği klasör adını tutar.

def is_relevant(candidate_row, target_row) -> bool: # Önerilen bir ürünün hedef ürünle gerçekten alakalı (doğru eşleşme) sayılıp sayılmayacağını kontrol eder.
    same_type = candidate_row["articleType"] == target_row["articleType"] # Öncelikle önerilen ürünün kategorisi/türü (ör. Sports Shoes) hedef ürünle birebir aynı mı diye bakar.
    same_attr = ( # Türün yanında rengi veya kullanım tarzı (Sports, Casual vb.) da uyuşuyor mu kontrol eder.
        candidate_row["baseColour"] == target_row["baseColour"]
        or candidate_row["usage"] == target_row["usage"]
    )
    return bool(same_type and same_attr) # Hem ürün türü hem de renk/tarz kriteri tutuyorsa True (alakalı) döndürür.

def compute_metrics_for_results(results: pd.DataFrame, target_row, total_relevant: int, top_k: int = 10): # Tek bir sorgudan dönen Top-K sonuç listesi için Precision, Recall ve MRR skorlarını hesaplar.
    hits = [is_relevant(row, target_row) for _, row in results.iterrows()] # Dönen her bir ürün için True/False (isabet etti/etmedi) listesi çıkarır.
    p5 = sum(hits[:5]) / 5.0 # İlk 5 önerinin yüzde kaçının doğru eşleşme olduğunu (Precision@5) hesaplar.
    p10 = sum(hits[:top_k]) / float(top_k) # İlk K (10) önerinin yüzde kaçının doğru eşleşme olduğunu (Precision@10) hesaplar.
    r10 = sum(hits[:top_k]) / float(total_relevant) if total_relevant > 0 else 0.0 # Katalogdaki tüm ilgili ürünlerin kaçta kaçının ilk 10'a girebildiğini (Recall@10) hesaplar.
    mrr10 = next((1.0 / (rank + 1) for rank, h in enumerate(hits[:top_k]) if h), 0.0) # İlk doğru ürünün kaçıncı sırada bulunduğuna bakarak 1/sıra değerini (MRR@10) verir; hiç yoksa 0 döner.
    return p5, p10, r10, mrr10 # Hesaplanan 4 metriği birlikte döndürür.

def run_ablation_and_alpha_sweep( # 4'lü ablasyon deneyini ve farklı alpha ağırlıklarının etkisini tek seferde çalıştıran ana değerlendirme fonksiyonu.
    num_samples: int = 100,
    top_k: int = 10,
    history_size: int = 10,
    default_alpha: float = 0.3,
    alphas: list[float] = None,
    seed: int = 42,
):
    if alphas is None: # Dışarıdan özel bir alpha listesi verilmediyse 0.0'dan 0.8'e kadar standart test aralığını ayarlar.
        alphas = [0.0, 0.2, 0.4, 0.6, 0.8]

    os.makedirs(RESULTS_DIR, exist_ok=True) # Çıktıların yazılacağı results/ klasörü yoksa otomatik oluşturur, varsa hata vermez.
    retriever = ProductRetriever(load_generator=True) # Hem CLIP hem de SD-Turbo modellerini yükleyerek tam arama motorunu başlatır.
    df = retriever.df # Temizlenmiş 44 binlik katalog tablosuna kısa yoldan erişmek için referans alır.
    test_df = df.sample(n=num_samples, random_state=seed) # Her çalıştırmada aynı 100 test ürününü seçmek için sabit seed ile deterministik örnekleme yapar.

    # Her ornek icin metin vektoru, SD-Turbo gorsel vektoru ve sizintisiz kullanici vektorunu 1 kez hazirlar
    cached_samples = [] # Aynı ürün için SD-Turbo'yu her alpha değerinde tekrar tekrar çalıştırmamak adına vektörleri önbellekte tutacağımız liste.
    for target_idx, target in tqdm(test_df.iterrows(), total=num_samples, desc="Sorgular Hazirlaniyor"): # Seçilen 100 test ürününün her birini tek tek dönüp vektörlerini önceden hazırlar.
        query = f"{target['baseColour']} {target['articleType']}" # Ürünün rengi ve türünü birleştirerek doğal bir arama sorgusu (ör. "Black Tshirts") oluşturur.
        text_vec = retriever.encode_text(query) # Metin sorgusunu CLIP metin kodlayıcısından geçirip 512 boyutlu birim vektörünü çıkarır.

        gen_img = retriever.generate_image(query, num_inference_steps=2, seed=seed) # Aynı sorgu için SD-Turbo ile 2 adımda beyaz arka planlı referans ürün görseli üretir.
        img_vec = retriever.encode_image(gen_img) # Üretilen bu sentetik görseli CLIP görüntü kodlayıcısından geçirip 512 boyutlu görsel vektörünü alır.

        liked_indices = get_persona_indices( # Hedef ürünün tarz ve rengine uyan geçmiş beğeniler seçer; exclude_idx ile hedef ürünün kendisini hariç tutarak veri sızıntısını engeller.
            df,
            usage=target["usage"],
            base_colour=target["baseColour"],
            n=history_size,
            exclude_idx=int(target_idx),
            random_state=seed,
        )
        user_vec = compute_user_vector(retriever.embeddings, liked_indices) # Seçilen geçmiş ürünlerin vektör ortalamasını alıp normalize ederek kullanıcı tarz vektörünü üretir.

        total_relevant = len( # Recall@10 paydasında kullanılmak üzere katalogdaki toplam alakalı ürün sayısını hesaplar.
            df[
                (df["articleType"] == target["articleType"])
                & ((df["baseColour"] == target["baseColour"]) | (df["usage"] == target["usage"]))
            ]
        )

        cached_samples.append( # Hazırlanan tüm vektörleri ve hedef bilgilerini hızlı değerlendirme yapabilmek için sözlük halinde önbelleğe ekler.
            {
                "target": target,
                "text_vec": text_vec,
                "img_vec": img_vec,
                "user_vec": user_vec,
                "liked_indices": liked_indices,
                "total_relevant": total_relevant,
            }
        )

    def evaluate_setting(use_generative: bool, alpha: float): # Önbelleğe alınmış 100 örnek üzerinde seçilen mod (metin/üretken) ve alpha değeri için ortalama skorları hesaplar.
        p5_list, p10_list, r10_list, mrr_list = [], [], [], [] # Her bir test örneğinin metriklerini toplayacağımız boş listeler.
        for item in cached_samples: # Önceden hazırlanmış 100 örneği sırayla değerlendirir.
            q_vec = item["img_vec"] if use_generative else item["text_vec"] # Üretken mod açıksa SD-Turbo görsel vektörünü, değilse doğrudan metin vektörünü sorgu olarak seçer.
            u_vec = item["user_vec"] if alpha > 0.0 else None # Alpha 0'dan büyükse kullanıcı tarz vektörünü devreye alır, 0 ise kişiselleştirmeyi kapatır.
            final_vec = retriever.fuse_vectors(q_vec, user_vec=u_vec, alpha = alpha) # Sorgu vektörü ile kullanıcı vektörünü alpha oranında birleştirip L2 normalize eder.
            exclude = item["liked_indices"] if alpha > 0.0 else None # Kişiselleştirme açıkken kullanıcının zaten beğendiği ürünlerin tekrar önerilmemesi için hariç tutulacak indeksleri belirler.
            res = retriever.search_by_vector(final_vec, top_k = top_k, exclude_indices = exclude) # Oluşan final vektörle FAISS indeksinde arama yapıp beğeni geçmişi dışındaki en yakın Top-K ürünü getirir.
            p5, p10, r10, mrr = compute_metrics_for_results( # Gelen öneri listesinin hedef ürüne göre 4 başarı metriğini hesaplar.
                res, item["target"], item["total_relevant"], top_k = top_k
            )
            p5_list.append(p5) # Bu sorgunun Precision@5 skorunu listeye ekler.
            p10_list.append(p10) # Bu sorgunun Precision@10 skorunu listeye ekler.
            r10_list.append(r10) # Bu sorgunun Recall@10 skorunu listeye ekler.
            mrr_list.append(mrr) # Bu sorgunun MRR@10 skorunu listeye ekler.

        return { # 100 sorgunun tamamının ortalamasını alıp sözlük olarak döndürür.
            "Precision@5": float(np.mean(p5_list)),
            "Precision@10": float(np.mean(p10_list)),
            "Recall@10": float(np.mean(r10_list)),
            "MRR@10": float(np.mean(mrr_list)),
        }

    # 1) 4'lu Ablasyon Calismasi
    ablation_configs = [ # Raporda karşılaştırılacak 4 temel sistem konfigürasyonunu (etiket, görsel üretim açık mı, alpha değeri) tanımlar.
        ("Text-Only (alpha=0)", False, 0.0),
        ("Generative Only (alpha=0)", True, 0.0),
        (f"Personalized Text (alpha={default_alpha})", False, default_alpha),
        (f"Full Model (alpha={default_alpha})", True, default_alpha),
    ]

    ablation_rows = [] # Her konfigürasyonun sonuç satırını tutacak liste.
    for label, use_gen, alpha_val in ablation_configs: # 4 konfigürasyonu sırayla değerlendirip sonuçlarını toplar.
        metrics = evaluate_setting(use_generative = use_gen, alpha = alpha_val) # İlgili ayarın ortalama metriklerini hesaplar.
        metrics["Configuration"] = label # Tabloda hangi ayara ait olduğu görünsün diye konfigürasyon adını ekler.
        ablation_rows.append(metrics) # Satırı ablasyon sonuç listesine ekler.

    ablation_df = pd.DataFrame(ablation_rows)[ # Sütun sırasını düzenli tutarak sonuçları Pandas DataFrame'e dönüştürür.
        ["Configuration", "Precision@5", "Precision@10", "Recall@10", "MRR@10"]
    ]
    ablation_csv = os.path.join(RESULTS_DIR, "ablation_results.csv") # Ablasyon CSV dosyasının kaydedileceği tam yolu oluşturur.
    ablation_df.to_csv(ablation_csv, index=False) # Tabloyu satır numarası olmadan diske kaydeder.

    print("\n=== 4-WAY ABLATION RESULTS ===") # 4'lü ablasyon sonuç tablosunu terminalde okunaklı şekilde yazdırır.
    print(ablation_df.to_string(index=False))

    # 2) Alpha Duyarlilik Taramasi
    sweep_rows = [] # Farklı alpha değerlerinin metin ve tam model üzerindeki etkisini tutacak liste.
    for a in alphas: # Belirlenen her alpha değeri (0.0, 0.2, 0.4, 0.6, 0.8) için iki modeli birden test eder.
        text_m = evaluate_setting(use_generative=False, alpha=a) # Sadece metin + kişiselleştirme kombinasyonunun o alpha'daki skorlarını hesaplar.
        gen_m = evaluate_setting(use_generative=True, alpha=a) # Üretken görsel + kişiselleştirme (Full Model) kombinasyonunun skorlarını hesaplar.
        sweep_rows.append({"Model": "Personalized Text", "alpha": a, **text_m}) # Metin modeli satırını listeye ekler.
        sweep_rows.append({"Model": "Full Model (Generative)", "alpha": a, **gen_m}) # Tam model satırını listeye ekler.

    sweep_df = pd.DataFrame(sweep_rows) # Alpha taraması sonuçlarını tabloya çevirir.
    sweep_csv = os.path.join(RESULTS_DIR, "alpha_sweep.csv") # Alpha taraması CSV dosyasının yolunu belirler.
    sweep_df.to_csv(sweep_csv, index=False) # Sonuçları kalıcı olarak diske yazar.

    print("\n=== ALPHA SWEEP RESULTS ===") # Alpha duyarlılık sonuçlarını terminale basar.
    print(sweep_df.to_string(index=False))

    # 3) Rapor Grafikleri
    plot_ablation_chart(ablation_df, os.path.join(RESULTS_DIR, "ablation_chart.png")) # 4'lü ablasyon sütun grafiğini çizip results/ klasörüne kaydeder.
    plot_alpha_sweep_chart(sweep_df, os.path.join(RESULTS_DIR, "alpha_sweep_chart.png")) # Alpha ağırlığı değişim çizgi grafiğini çizip results/ klasörüne kaydeder.
    print(f"\nSonuclar ve grafikler '{RESULTS_DIR}/' klasorune kaydedildi.") # Tüm işlemlerin bittiğini kullanıcıya bildirir.

def plot_ablation_chart(ablation_df: pd.DataFrame, out_path: str): # 4 konfigürasyonun Precision@5, Precision@10 ve MRR@10 skorlarını gruplu sütun grafiği olarak çizer.
    metrics = ["Precision@5", "Precision@10", "MRR@10"] # Grafikte yan yana karşılaştırılacak ana metrikler (Recall ölçeği çok küçük olduğu için ayrı tutulur).
    x = np.arange(len(ablation_df)) # Her konfigürasyon için x ekseninde temel konumları oluşturur.
    width = 0.25 # Yan yana duracak üç sütunun her birinin genişliğini belirler.

    fig, ax = plt.subplots(figsize=(9, 4.8)) # Rapor düzenine uygun boyutta boş bir grafik figürü açar.
    for i, m in enumerate(metrics): # Her metriği hafifçe sağa/sola kaydırarak gruplu sütunlar halinde çizer.
        ax.bar(x + (i - 1) * width, ablation_df[m], width, label=m)

    ax.set_ylabel("Score") # Y ekseni başlığını ekler.
    ax.set_title("Four-Way Ablation Study Results") # Grafiğin üst başlığını belirler.
    ax.set_xticks(x) # X ekseni işaretlerini konfigürasyon merkezlerine yerleştirir.
    ax.set_xticklabels(ablation_df["Configuration"], rotation=12, ha="right") # Uzun etiketlerin birbirine girmemesi için hafif eğimli yazar.
    ax.set_ylim(0, 1.0) # Skorlar 0 ile 1 arasında olduğu için y eksenini sabitler.
    ax.grid(axis="y", linestyle="--", alpha=0.4) # Değerlerin kolay okunması için yatay kesikli ızgara ekler.
    ax.legend() # Hangi rengin hangi metriği gösterdiğini belirten açıklamayı ekler.
    plt.tight_layout() # Kenar boşluklarını otomatik ayarlayarak yazıların kesilmesini önler.
    plt.savefig(out_path, dpi=300) # Akademik rapor kalitesinde (300 DPI) PNG dosyası olarak kaydeder.
    plt.close() # Bellek sızıntısını önlemek için çizilen figürü kapatır.

def plot_alpha_sweep_chart(sweep_df: pd.DataFrame, out_path: str): # Kişiselleştirme ağırlığı (alpha) arttıkça Precision@5 ve MRR@10 değişimini çizgi grafiğiyle gösterir.
    fig, ax = plt.subplots(figsize=(8, 4.5)) # Çizgi grafiği için uygun boyutta figür oluşturur.
    for model_name in sweep_df["Model"].unique(): # Personalized Text ve Full Model için ayrı ayrı eğriler çizer.
        sub = sweep_df[sweep_df["Model"] == model_name] # Sadece ilgili modele ait satırları filtreler.
        ax.plot(sub["alpha"], sub["Precision@5"], marker="o", label=f"{model_name} - P@5") # Alpha değerine karşı Precision@5 değişimini düz çizgiyle çizer.
        ax.plot(sub["alpha"], sub["MRR@10"], marker="s", linestyle="--", label=f"{model_name} - MRR@10") # Alpha değerine karşı MRR@10 değişimini kesikli çizgiyle çizer.

    ax.set_xlabel("Personalization Weight (alpha)") # X eksenine kişiselleştirme ağırlığı etiketini koyar.
    ax.set_ylabel("Score") # Y eksenine skor etiketini koyar.
    ax.set_title("Effect of Personalization Weight on Retrieval Quality") # Grafiğe açıklayıcı başlık ekler.
    ax.set_ylim(0, 1.0) # Y eksenini 0-1 aralığında tutar.
    ax.grid(True, linestyle="--", alpha=0.4) # Hem yatay hem dikey hafif ızgara çizgileri ekler.
    ax.legend() # Eğri açıklamalarını grafiğe yerleştirir.
    plt.tight_layout() # Etiketlerin dışarı taşmaması için yerleşimi sıkılaştırır.
    plt.savefig(out_path, dpi=300) # Grafiği yüksek çözünürlükte (300 DPI) diske kaydeder.
    plt.close() # Figürü bellekten temizler.

if __name__ == "__main__": # Dosya doğrudan terminalden çalıştırıldığında 100 örnek ve 10 beğenilik geçmişle tüm deneyleri başlatır.
    run_ablation_and_alpha_sweep(num_samples=100, top_k=10, history_size=10, default_alpha=0.3)