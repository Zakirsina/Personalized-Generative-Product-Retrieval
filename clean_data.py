import os # Dosya yolu birleştirme ve bir dosyanın diskte olup olmadığını kontrol etmeyi sağlar.
import pandas as pd # CSV dosyalarını tablo halinde okuyup işlemeyi sağlar.

Data_directory = "data" # Veri setinin bulunduğu ana kalsör yolunu tanımlar.
Image_directory = os.path.join(Data_directory, "images") # Ürün fotoğraflarının bulunduğu alt klasör yolunu işletim sistemine uygun şekilde oluşturur.

df = pd.read_csv(os.path.join(Data_directory, "styles.csv"), on_bad_lines = "skip") # Ürün bilgilerini içeren CSV dosyasını biçimi bozuk satırları atlayar tabloya yüklemeyi sağlar.

df["image_path"] = df["id"].apply(lambda x: os.path.join(Image_directory, f"{x}.jpg")) # Tablodaki her satırın id değerini alır ve sonuna jpg ekleyerek o ürünün fotoğraf yolunu oluşturur.
df = df[df["image_path"].apply(os.path.exists)].copy() # Fotoğrafı olmayan satırları ayıklar eksik satır yüzünden programın çökmesini engeller. 

df = df.dropna(subset = ["masterCategory", "subCategory", "articleType", "baseColour", "usage", "productDisplayName"]) # Ana kategori, alt kategori, ürün türü, renk, kullanım tarzı veya ürün adı eksik olan satırları tablodan silmeyi sağlar.
df = df.reset_index(drop = True) # Silinen satırlardan sonra bozulan indeks numaralarını 0'dan başlayacak şekilde yeniden sıralar. drop = True eski satır numaralarının ekstra bir sütun olarak tabloda kalmasını engeller.

df.to_csv(os.path.join(Data_directory, "clean_styles.csv"), index = False) # Temizlenen veri setini fazladan indeks sütunu eklemeden yeni bir CSV dosyasına kaydetmeyi sağlar. Yani sıra numaralarını ilk sütunmuş gibi dosyaya yazmamayı sağlar.
print(f"Temizlenen toplam ürün sayısı: {len(df)}") # Temizleme işleminden sonra elde kalan toplam ürün sayısını terminale yazdırmayı sağlar.