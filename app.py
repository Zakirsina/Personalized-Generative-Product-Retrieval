import os # Ürün fotoğraflarının dosya yollarını oluşturmak ve diskte var olup olmadığını kontrol etmek için kullanılır.
import streamlit as st # Projeyi tarayıcı üzerinden etkileşimli bir web arayüzü olarak çalıştırmak için kullanılır.
from PIL import Image # Katalogdaki ürün fotoğraflarını diskten açıp arayüzde göstermek için kullanılır.

from recommend import ( # Daha önce yazdığımız arama motoru sınıfını, sabitleri ve kullanıcı profili yardımcı fonksiyonlarını içe aktarır.
    DATA_DIR,
    PRESET_PERSONAS,
    ProductRetriever,
    compute_user_vector,
    get_persona_indices,
)

st.set_page_config(page_title="Personalized Generative Product Retrieval", layout="wide") # Tarayıcı sekmesinin başlığını ayarlar ve ürün kartlarının yan yana rahat sığması için geniş ekran düzenini açar.


@st.cache_resource # Arayüzde her buton tıklamasında veya kaydırıcı değişiminde CLIP, SD-Turbo ve FAISS indeksinin baştan yüklenmesini engeller, modelleri bellekte sabit tutar.
def load_retriever(): # Arama motorunu görsel üretici (SD-Turbo) açık şekilde bir kez başlatıp önbelleğe alır.
    return ProductRetriever(load_generator=True)


def get_image_path(product_id) -> str: # Tablodaki ürün ID'sine karşılık gelen fotoğrafın data/images klasöründeki tam dosya yolunu oluşturur.
    return os.path.join(DATA_DIR, "images", f"{int(product_id)}.jpg")


def main(): # Streamlit web uygulamasının tüm bileşenlerini ve kullanıcı etkileşimlerini yöneten ana fonksiyon.
    st.title("Personalized Generative Product Retrieval") # Sayfanın en üstüne projenin ana başlığını yazar.
    st.caption("SD-Turbo + CLIP (ViT-B/32) + Dynamic User Style Centroids + FAISS IndexFlatIP") # Başlığın altına sistemde kullanılan temel teknolojileri özetleyen alt başlık ekler.

    with st.spinner("Modeller ve FAISS indeksi yükleniyor..."): # İlk açılışta modeller belleğe yüklenirken kullanıcıya dönen yükleme animasyonu gösterir.
        retriever = load_retriever() # Önbellekteki (veya yeni başlatılan) arama motoru nesnesini alır.

    df = retriever.df # Katalogdaki ürün bilgilerine hızlı erişmek için temizlenmiş tabloyu kısa değişkene atar.

    # --- SOL PANEL ---
    st.sidebar.header("Search & Personalization Settings") # Sol kenar çubuğunda arama ve kişiselleştirme ayarları bölümünü başlatır.

    mode_map = { # Arayüzde kullanıcıya görünecek anlaşılır mod isimlerini recommend() fonksiyonunun beklediği dahili mod adlarıyla eşleştirir.
        "Full Model (Generative + Personalized)": "full",
        "Personalized Text (CLIP Text + Profile)": "personalized_text",
        "Non-Personalized Generative (SD-Turbo)": "generative",
        "Text-Only Baseline (CLIP Text)": "text_only",
    }
    mode_label = st.sidebar.selectbox("Retrieval Mode", list(mode_map.keys())) # Kullanıcının 4 farklı arama/ablasyon modundan birini seçebileceği açılır menü oluşturur.
    mode = mode_map[mode_label] # Seçilen menü etiketinin arka plandaki kod karşılığını alır.

    is_personalized = mode in ("personalized_text", "full") # Seçili modun kişiselleştirme kullanıp kullanmadığını kontrol eder.
    alpha = st.sidebar.slider( # Kullanıcı tarzının aramaya ne kadar etki edeceğini canlı ayarlayan alpha kaydırıcısını oluşturur; kişiselleştirme kapalıysa pasif yapar.
        "Personalization Weight (α)",
        min_value=0.0,
        max_value=0.9,
        value=0.3 if is_personalized else 0.0,
        step=0.05,
        disabled=not is_personalized,
    )
    top_k = st.sidebar.slider("Number of Results (Top-K)", min_value=5, max_value=15, value=5, step=5) # Ekranda kaç adet gerçek katalog ürünü listeleneceğini seçtirir.
    seed = st.sidebar.number_input("Generation Seed", min_value=0, max_value=9999, value=42, step=1) # SD-Turbo görsel üretiminde tekrarlanabilir sonuçlar almak veya farklı varyasyonlar denemek için seed girişi ekler.

    st.sidebar.divider() # Arama ayarları ile kullanıcı profili ayarları arasına ayırıcı çizgi çeker.
    st.sidebar.subheader("User Style Profile") # Sol panelde kullanıcı tarz profili alt başlığını ekler.

    profile_type = st.sidebar.radio("Profile Source", ["Preset Persona", "Custom Product Likes"]) # Hazır persona seçimi ile katalogdan elle ürün beğenme arasında geçiş yapmayı sağlar.
    liked_indices = [] # Seçilen veya beğenilen ürünlerin katalog satır indekslerini tutacak başlangıç listesi.

    if profile_type == "Preset Persona": # Kullanıcı hazır sanal profillerden birini kullanmayı seçtiyse bu blok çalışır.
        persona_name = st.sidebar.selectbox("Select Persona", list(PRESET_PERSONAS.keys())) # Hazır tanımlı 4 personadan birini seçtirir.
        history_size = st.sidebar.slider("Liked History Size (M)", min_value=5, max_value=20, value=10, step=1) # Profil vektörü hesaplanırken kaç adet geçmiş ürün kullanılacağını belirler.
        usage, colour = PRESET_PERSONAS[persona_name] # Seçilen personanın kullanım tarzı ve ana renk bilgisini sözlükten çeker.
        liked_indices = get_persona_indices(df, usage=usage, base_colour=colour, n=history_size, random_state=42) # Katalogdan bu personaya uyan deterministik ürün indekslerini getirir.
    else: # Kullanıcı kendi beğendiği ürünleri katalogdan tek tek seçmek isterse bu blok çalışır.
        filter_keyword = st.sidebar.text_input("Filter catalog to pick likes", value="Nike") # 44 bin ürün arasında kolay arama yapabilmek için marka veya ürün adı filtresi sunar.
        candidates = df[ # Girilen anahtar kelimeyi ürün adında büyük/küçük harf duyarsız arayıp ilk 50 adayı listeler.
            df["productDisplayName"].astype(str).str.contains(filter_keyword, case=False, na=False)
        ].head(50)
        options = { # Çoklu seçim kutusunda okunaklı etiket gösterip arka planda orijinal satır indeksini tutacak sözlüğü kurar.
            f"{row['id']} - {row['productDisplayName']} ({row['baseColour']})": int(idx)
            for idx, row in candidates.iterrows()
        }
        selected_labels = st.sidebar.multiselect("Select Liked Items", list(options.keys())) # Kullanıcının beğendiği birden fazla ürünü işaretlemesini sağlar.
        liked_indices = [options[lbl] for lbl in selected_labels] # İşaretlenen ürün etiketlerini gerçek katalog satır indekslerine çevirir.

    user_vec = compute_user_vector(retriever.embeddings, liked_indices) # Seçili ürünlerin CLIP vektör ortalamasından L2 normalize kullanıcı tarz vektörünü hesaplar.

    # --- ANA EKRAN ---
    with st.expander(f"Active User Profile History ({len(liked_indices)} items)", expanded=False): # Aktif profilin beğendiği örnek ürünleri ekranı kalabalıklaştırmadan açılır kutu içinde gösterir.
        if liked_indices: # Profilde en az bir beğenilen ürün varsa ilk 5 tanesinin fotoğrafını yan yana önizleme olarak basar.
            preview_cols = st.columns(5) # 5 sütunluk yatay önizleme ızgarası oluşturur.
            for i, idx in enumerate(liked_indices[:5]): # Beğenilen ürünlerin ilk 5'ini sırayla sütunlara yerleştirir.
                row = df.iloc[idx] # Satır indeksinden ilgili ürünün metadata bilgilerini alır.
                img_path = get_image_path(row["id"]) # Ürünün diskteki fotoğraf yolunu hazırlar.
                with preview_cols[i]: # İlgili sütunun içine ürün fotoğrafını ve kısa açıklamasını ekler.
                    if os.path.exists(img_path): # Fotoğraf diskte mevcutsa açıp sütun genişliğine göre gösterir.
                        st.image(Image.open(img_path), use_container_width=True)
                    st.caption(f"{row['productDisplayName']} ({row['baseColour']})") # Fotoğrafın altına ürün adı ve rengini yazar.
        else: # Henüz hiç ürün seçilmemişse kullanıcıya bilgi mesajı gösterir.
            st.info("Kişiselleştirme için sol panelden bir persona veya ürün seçin.")

    col_input, col_btn = st.columns([5, 1]) # Arama kutusu ile arama butonunu aynı satırda 5'e 1 oranında hizalar.
    with col_input: # Sol geniş sütuna kullanıcının aramak istediği ürünü tarif edeceği metin kutusunu koyar.
        prompt = st.text_input(
            "Describe the product you are looking for:",
            value="black running sports shoes",
        )
    with col_btn: # Sağ dar sütuna arama butonunu metin kutusuyla aynı hizaya gelecek şekilde yerleştirir.
        st.write("") # Butonu metin kutusunun etiketiyle hizalamak için üstten boşluk bırakır.
        st.write("")
        run_search = st.button("Search", type="primary", use_container_width=True) # Tıklandığında arama hattını tetikleyecek ana butonu oluşturur.

    if run_search and prompt.strip(): # Search butonuna basıldıysa ve metin kutusu boş değilse öneri sürecini başlatır.
        with st.spinner("Sorgu işleniyor ve katalogda aranıyor..."): # SD-Turbo üretimi, vektör füzyonu ve FAISS araması sürerken bekleme animasyonu gösterir.
            results, gen_img = retriever.recommend( # Seçili mod, alpha değeri ve kullanıcı vektörüyle Top-K öneriyi getirir; kullanıcının zaten beğendiği ürünleri hariç tutar.
                prompt=prompt.strip(),
                mode=mode,
                user_vec=user_vec,
                alpha=alpha if is_personalized else 0.0,
                top_k=top_k,
                seed=int(seed),
                exclude_indices=liked_indices if is_personalized else None,
            )

        if gen_img is not None: # Üretken modlardan biri seçildiyse SD-Turbo'nun oluşturduğu referans görseli ve özet ayarları ekrana basar.
            st.subheader("Generated Visual Reference (SD-Turbo)") # Üretilen referans görsel bölümünün başlığını yazar.
            gen_col, info_col = st.columns([1, 3]) # Solda görsel, sağda kullanılan parametre bilgileri olacak şekilde iki sütun açar.
            with gen_col: # SD-Turbo çıktısını prompt açıklamasıyla birlikte ekranda gösterir.
                st.image(gen_img, caption=f'Prompt: "{prompt}"', use_container_width=True)
            with info_col: # Arama sırasında aktif olan mod, alpha ağırlığı ve profil boyutunu özet liste olarak yazar.
                st.markdown(
                    f"""
- **Mode:** `{mode_label}`
- **Personalization Weight (α):** `{alpha if is_personalized else 0.0:.2f}`
- **Profile Items Used:** `{len(liked_indices)}`
                    """
                )

        st.subheader(f"Top-{len(results)} Closest Real Catalog Products") # FAISS'ten dönen gerçek katalog ürünlerinin başlığını ekler.
        cols_per_row = 5 # Her satırda 5 ürün kartı olacak şekilde ızgara düzenini belirler.
        rows_list = list(results.iterrows()) # Sonuç tablosundaki satırları 5'erli dilimleyebilmek için listeye çevirir.

        for start in range(0, len(rows_list), cols_per_row): # Sonuçları 5'erli satırlar halinde döngüye sokar.
            cols = st.columns(cols_per_row) # O satır için 5 eşit genişlikte kart sütunu oluşturur.
            for col, (_, row) in zip(cols, rows_list[start : start + cols_per_row]): # Her ürünü kendi sütununa sırayla yerleştirir.
                img_path = get_image_path(row["id"]) # Önerilen ürünün fotoğraf dosya yolunu oluşturur.
                with col: # Kartın içeriğini (fotoğraf, isim, kategori/renk bilgisi ve kosinüs benzerliği) çizer.
                    if os.path.exists(img_path): # Ürün fotoğrafı diskte varsa ekrana basar, yoksa uyarı gösterir.
                        st.image(Image.open(img_path), use_container_width=True)
                    else:
                        st.warning("Image missing")
                    st.markdown(f"**{row['productDisplayName']}**") # Ürünün tam adını kalın yazı ile gösterir.
                    st.caption( # Ürünün ID, kategori, renk ve kullanım tarzı etiketlerini fotoğraf altında küçük puntoda verir.
                        f"ID: {row['id']} | {row['articleType']} | {row['baseColour']} | {row['usage']}"
                    )
                    st.metric("Cosine Similarity", f"{row['similarity']:.4f}") # FAISS'ten dönen kosinüs benzerlik skorunu 4 ondalık basamakla metrik kutusunda gösterir.


if __name__ == "__main__": # Dosya `streamlit run app.py ile çalıştırıldığında ana uygulama fonksiyonunu başlatır.
    main()