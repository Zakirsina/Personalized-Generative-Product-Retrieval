import os 
import faiss # Binlerce ürün vektörü arasında milisaniyeler içinde en yakın komşu (benzerlik) araması yapan indeks yapısını kurar.
import torch # PyTorch derin öğrenme kütüphanesini ve GPU(cuda) kontrolünü içeri aktarır.
import numpy as np # Vektör matrislerini birleştirmek ve .npy şeklinde diske kaydetmek için kullanılır.
import pandas as pd
from PIL import Image # Ürün fotoğraflarını açıp RGB formatına dönüştürmek için kullanılır.
from tqdm import tqdm # Döngü çalışırken terminalde canlı ilerleme çubuğu ve kalan süre gösterilir.
from transformers import CLIPModel, CLIPProcessor # Görselleri vektöre çevirecek olan CLIP yapay zeka modelini ve görselleri modelin anlayacağı boyut/piksel formatına sokan ön işleyiciyi içe aktarır.

Data_directory = "data" 
Model_name = "openai/clip-vit-base-patch32" # Hugging Face üzerinde indirilecek standart CLIP modelinin adını tutar (her görsel için 512 boyutlu vektör üretir).
Batch_size = 64 # Görsellerin tek tek değil ekran kartına 64'erli paketler halinde verilmesini sağlar. (GPU'yu tam verimli kullanıp işlemi hızlandırır.)

device = "cuda" if torch.cuda.is_available() else "cpu" # Bilgisayarda cuda çekirdekli GPU varsa cuda yoksa cpu seçmeyi sağlar.
print(f"Kullanılan cihaz: {device}") # İşlemin ekran kartında mı yoksa işlemcide mi çalıştığını terminale yazar.

df = pd.read_csv(os.path.join(Data_directory, "clean_styles.csv")) # Temzilediğim ürün lsitesini tabloya yükler.

model = CLIPModel.from_pretrained(Model_name).to(device) # CLIP modelinin eğitilmiş ağırlıklarını indirir/yükler ve seçilen cihaza taşır.
processor = CLIPProcessor.from_pretrained(Model_name) # Görselleri CLIP'in beklediği 224x224 boyutuna ve piksel aralığına otomatik hazırlayan işleyiciyi yükler.
model.eval() # Modeli eğitim modundan evaluation moduna alır. Dropout gibi rastgelikleri kapatır, sabit ve kararlı vektörler üretilmesini sağlar.

all_embeddings = [] # Her 64'lük paketten çıkan vektör matrislerini sırayla toplayacağımız boş listeyi oluşturur.
image_paths = df["image_path"].tolist() # Tablodaki tüm fotoğraf yollarını hızlı döngü kurabilmek için düz python listesine çevirir.

for i in tqdm(range(0, len(image_paths), Batch_size), desc = "CLIP Vektör Çıkarımı"): # 0'dan başlayarak toplam ürün sayısına kadar 64'er atlayarak ilerler ve terminalde ilerleme çubuğu gösterir.
    batch_paths = image_paths[i : i + Batch_size] # O adımda işlenecek sıradaki 64 fotoğrafın dosya yolunu dilimler.
    images = [] # 64 görseli tutacak geçici listeyi oluşturur.
    for path in batch_paths: # 64 dosya yolunun her birini tek tek dolaşır.
        try:
            images.append(Image.open(path).convert("RGB")) # Fotoğrafı diskten açar siyah-beyaz veya gri tonlamalı olabilecek görsellerde hata çıkmamamsı için 3 kanallı RGB formatına çevirip listeye ekler.
        except Exception:
            images.append(Image.new("RGB", (224, 224), color = (255, 255, 255))) # Eğer fotoğraflar arasında bozuk veya boş bir dosya çıkarsa programın çökmesini engeller ve FAISS indeksi kaymaması için yerine boş bir beyaz kare koyar.

    inputs = processor(images = images, return_tensors = "pt", padding = True).to(device) # Bu satır diskten açtığımız 64 ham fotoğrafı CLIP modelinin anlaybileceği tek bir sayısal pakete çevirir ve hesaplama yapılabilmesi için ekran kartına yada işlemciye taşır.
    with torch.no_grad(): # Eğitim yapmadığımız için gradyan (türev) hesaplamasını kapatır böylelikle ekran kartı belleğinden büyük tasarruf sağlar ve işlemi hızlandırır.
        features = model.get_image_features(**inputs) # 64 görseli CLIP'in görüntü kodlayıcısından geçirip her biri 512 sayıdan oluşan (64, 512) boyutlu vektör matrisini çıkarır.
        if not isinstance(features, torch.Tensor): # Çıktı doğrudan PyTorch tensörü yani ham sayı vektörü değilse çalışır. bir nesne olarak döndüyse içindek asıl vektör tensörünü çıkarır.
            features = features.pooler_output # Çıktı doğrudan PyTorch tensörü yani ham sayı vektörü değilse bir nesne olarak döndüyse içindek asıl vektör tensörünü çıkarır.

        features = features / features.norm(p = 2, dim = -1, keepdim = True) # Bu satır L2 normalizasyonu yaparak yani her ürün vektörünü kendi uzunluğuna bölerek boyunu tam olarak 1'e eşitler birim vektör haline getirir.
        all_embeddings.append(features.cpu().numpy().astype("float32")) # Vektörleri GPU'dan RAM'e oradan NumPy dizisine çevirir. FAISS'in zorunlu tuttuğu float32 veri tipine dönüştürüp ana listeye ekler.

embeddings = np.vstack(all_embeddings) # Liste içindeki tüm (64, 512)'lik parçaları alt alta yapıştırarak (toplam_ürün_sayısı, 512) boyutunda tek bir büyük matris yapar.
np.save(os.path.join(Data_directory, "image_embeddings.npy"), embeddings) # Bu matrisi image_embeddings.npy olarak diske kaydeder böylece diğer adımlarda CLIP'i tekrar çalıştırmamıza gerek kalmaz.

dim = embeddings.shape[1] # Her bir ürün vektörünün kaç sayıdan oluştuğunu (512) otomatik olarak okur.
index = faiss.IndexFlatIP(dim) # 512 sayılık vektörleri alabilecek boş bir FAISS arama motoru (indeks) oluşturur.
index.add(embeddings) # Katalogdaki tüm ürün vektörünün tamamını FAISS indeksine yükler.
faiss.write_index(index, os.path.join(Data_directory, "faiss_index.index")) # Şu ana kadar sadece bilgisayarın geçici belleğinde RAM duran dolu FAISS indeksini data/faiss_index.index adıyla kalıcı olarak diske kaydeder.

print(f"İndeksleme tamamlandı. Vektör boyutu: {embeddings.shape}")        