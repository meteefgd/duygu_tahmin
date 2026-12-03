[README.md](https://github.com/user-attachments/files/35819345/README.md)
# Duygu Tahmini: Mimik Pratiği ve Odak Koçu

**Otizm spektrumundaki çocuklar ve bireyler için, tarayıcıda çalışan yapay zekâ destekli mimik pratiği oyunu.**
Kullanıcı bir duyguyu taklit eder; sistem hem ifadenin **ne kadar benzediğini** hem de ifadenin **ne kadar süre kesintisiz tutulduğunu** (mimik odağı) ölçer ve anlık yönlendirme verir. Görüntüler cihazdan çıkmaz.

[![Canlı Demo](https://img.shields.io/badge/Canl%C4%B1%20Demo-GitHub%20Pages-2FCB8B?style=for-the-badge)](https://meteefgd.github.io/duygu_tahmin/)
[![Model](https://img.shields.io/badge/Model-ResNet18%20(ONNX)-4FA8F0?style=for-the-badge)](#model-ve-eğitim)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-83.6%25-brightgreen?style=for-the-badge)](#sonuçlar)
[![Macro F1](https://img.shields.io/badge/Macro%20F1-0.816-success?style=for-the-badge)](#sonuçlar)
[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-FFC93C?style=for-the-badge)](LICENSE)

> **Yapay Zekâ ile Duygu Analizi** proje yarışması için geliştirilmiştir.
> Bu proje bir tanı veya tedavi aracı **değildir**; uzman ve aile gözetiminde kullanılacak, destekleyici bir pratik aracıdır (bkz. [Etik ve sorumlu kullanım](#etik-gizlilik-ve-sorumlu-kullanım)).

**Bağlantılar:** [Canlı uygulama](https://meteefgd.github.io/duygu_tahmin/) · [GitHub deposu](https://github.com/meteefgd/duygu_tahmin) · [Eğitim not defteri](notebooks/train_emotion_model.ipynb) · [Hata matrisi](assets/confusion_matrix.png)

---

## İçindekiler

1. [Problem ve amaç](#problem-ve-amaç)
2. [Çözüm: neyi farklı yapıyor?](#çözüm-neyi-farklı-yapıyor)
3. [Uygulama modülleri](#uygulama-modülleri)
4. [Mimik odağı nasıl ölçülür?](#mimik-odağı-nasıl-ölçülür)
5. [Sistem mimarisi](#sistem-mimarisi)
6. [Veri seti](#veri-seti)
7. [Model ve eğitim](#model-ve-eğitim)
8. [Sonuçlar](#sonuçlar)
9. [Sınırlamalar](#sınırlamalar)
10. [Etik, gizlilik ve sorumlu kullanım](#etik-gizlilik-ve-sorumlu-kullanım)
11. [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
12. [Depo yapısı](#depo-yapısı)
13. [Yol haritası](#yol-haritası)
14. [Ekip, lisans ve atıflar](#ekip-lisans-ve-atıflar)

---

## Problem ve amaç

Otizm spektrumundaki bireylerin bir kısmı, yüz ifadelerini tanımada ve kendi yüzleriyle üretmede zorlanabilir. Bu becerilerin pratiği genellikle bir uzman veya aile üyesi eşliğinde, ayna karşısında ya da kartlarla yapılır. Bu yöntemler değerli olsa da çoğu zaman **nesnel bir geri bildirimden** ve **sürdürülebilir bir motivasyondan** yoksundur.

Mevcut duygu analizi uygulamalarının çoğu yalnızca "bu yüz hangi duyguyu gösteriyor?" sorusunu yanıtlar. Oysa pratik yapan bir kullanıcı için asıl sorular şunlardır:

- İfademi hedefe ne kadar yaklaştırdım?
- İfadeyi **ne kadar süre** koruyabildim?
- Bir sonraki denemede **neyi değiştirmeliyim?**

**Projenin amacı**, yüz ifadesi tanıma modelini pasif bir sınıflandırıcıdan çıkarıp, mimik üretimini ve **mimik odağını** (ifadeyi bilinçli olarak sürdürme becerisini) destekleyen, güvenli ve oyunlaştırılmış bir pratik ortamına dönüştürmektir.

## Çözüm: neyi farklı yapıyor?

| Özellik | Açıklama |
| :--- | :--- |
| **Aktif mimik koçluğu** | Model yalnızca etiket üretmez; hedef duyguya benzerliği 0-100 arası canlı gösterir ve "dudak köşelerini aşağı çek" gibi somut yönlendirme verir. |
| **Mimik odağı metriği** | Hedef ifadenin eşik üstünde **kesintisiz** sürdüğü en uzun süre (saniye) ölçülür. Amaç yalnızca bir an doğru yüz yapmak değil, ifadeyi tutabilmektir. |
| **İki yönlü pratik** | *Taklit et* (ifade üretme) ve *Tahmin et* (ifade tanıma) modları birlikte sunulur. |
| **Eğitmen / ebeveyn paneli** | Duygu bazında ortalama puan ve ortalama odak süresi, en çok zorlanılan duygu ve rozetler gösterilir. |
| **Gizlilik odaklı mimari** | Yüz tespiti ve duygu çıkarımı tamamen tarayıcıda (WASM) çalışır. Kamera görüntüsü hiçbir sunucuya gönderilmez. |
| **Kurulum gerektirmez** | Statik web uygulaması olarak GitHub Pages üzerinde yayındadır; sunucu maliyeti yoktur. |

## Uygulama modülleri

### 1. Taklit et (gerçek zamanlı kamera oyunu)
- Her oyunda 5 duygunun (`angry`, `happy`, `neutral`, `sad`, `surprise`) **hepsi** rastgele sırayla sorulur.
- Her tur: **2 saniye hazırlık** + **4 saniye ölçüm**. Hazırlık süresince ipucu metni gösterilir.
- Kamera çerçevesi yüz bulunduğunda yeşile döner; benzerlik çubuğu ve **mimik odağı sayacı** canlı güncellenir.
- Ölçüm sırasında her 700 ms'de, model hedef dışında bir duygu algılarsa kullanıcıya özel yönlendirme gösterilir. Örnek: *"Model seni şu an 'Normal' sandı. Dudak köşelerini aşağı çek, kaşlarının iç uçlarını yukarı kaldır."*
- Tur sonunda puan (0-100), yıldız (0-3) ve ifadenin tutulduğu süre gösterilir. 5 turda toplam 500 puan.

### 2. Tahmin et (görsel duygu tanıma testi)
- 5 soruluk quiz: gösterilen yüzün duygusu seçilir. Doğru cevap 20 puan, toplam 100 puan.
- Yanıttan sonra doğru duygu vurgulanır, böylece oyuncu hata üzerinden öğrenir.

### 3. Eğitmen / ebeveyn paneli
- Oyuncu bazlı filtreleme; duygu bazında ortalama puan **ve ortalama odak süresi**.
- Otomatik "en çok zorlanılan duygu" özeti.
- Rozetler: *İlk oyun, Gülen yüz, Şaşırtan, Kaşları çatan, Duygulu, Mimik ustası, Duygu dedektifi, **Odak ustası***.
- Veriler yalnızca cihazın `localStorage` alanında tutulur ve panelden tamamen silinebilir.

### Erişilebilirlik ve kullanım tasarımı
- Sade, yüksek kontrastlı arayüz; kısa ve tek adımlı yönergeler.
- `prefers-reduced-motion` desteği (hareket azaltma ayarına saygı), klavye odak göstergeleri ve ekran okuyucular için `aria-live` bölgeleri.
- Her duygu için emoji + metin + davranışsal ipucu birlikte sunulur.

## Mimik odağı nasıl ölçülür?

Kamera akışı yaklaşık 15 kare/sn işlenir. Her kare için hedef duygunun yumuşatılmış olasılığı hesaplanır (EMA, α = 0,5). İki ayrı ölçüm yapılır:

| Ölçüm | Tanım | Amaç |
| :--- | :--- | :--- |
| **Benzerlik puanı (0-100)** | 4 sn'lik ölçümde, 8 ardışık karelik kayan pencere ortalamalarının maksimumu | Tek karelik dalgalanmalardan etkilenmeden en iyi ifadeyi ölçmek |
| **Mimik odağı (sn)** | Hedef duygu olasılığının `≥ 0,5` kaldığı **en uzun kesintisiz süre** (en fazla 4 sn) | İfadeyi bilinçli olarak sürdürme becerisini ölçmek |

Eşik (`HOLD_P = 0.5`) `index.html` içinde tek bir sabittir; uzmanlar farklı kullanıcılar için ayarlayabilir. Odak süresi her tur için kaydedilir ve panelde duygu bazında ortalaması gösterilir.

> Not: Mimik odağı, bu projede tanımlanan bir **oyun metriğidir**; klinik olarak doğrulanmış bir dikkat veya konsantrasyon ölçümü değildir.

## Sistem mimarisi

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                  1. ÇEVRİMDIŞI EĞİTİM HATTI (PyTorch, GPU)                │
│  FERPlus ─► 48×48 gri tonlama + veri artırma ─► ResNet18 (transfer)       │
│                                          │                                │
│                                ONNX dışa aktarım (opset 17)               │
│                                          ▼                                │
│                              model.onnx (~44,7 MB)                        │
└──────────────────────────────────────────┬────────────────────────────────┘
                                           │
                                           ▼
┌───────────────────────────────────────────────────────────────────────────┐
│              2. İSTEMCİ TARAFI GERÇEK ZAMANLI ÇIKARIM (tarayıcı)          │
│                                                                           │
│  Web kamerası (640×480, ~15 FPS)                                          │
│      ▼                                                                    │
│  MediaPipe BlazeFace ─► yüz sınırlayıcı kutusu                            │
│      ▼                                                                    │
│  Canvas ön işleme ─► 1,3× kırpma + 48×48 gri tonlama                      │
│      ▼                                                                    │
│  ONNX Runtime Web (WASM) ─► logits [1, 5] ─► softmax + EMA                │
│      ▼                                                                    │
│  Benzerlik puanı + mimik odağı + yönlendirme ipucu + panel kaydı          │
└───────────────────────────────────────────────────────────────────────────┘
```

## Veri seti

Model, yüz ifadesi tanımada yaygın bir kıyaslama kümesi olan **FERPlus** üzerinde eğitilmiştir (Kaggle kopyası: `arnabkumarroy02/ferplus`). FERPlus, FER-2013 görüntülerinin kalabalık kaynaklı (crowd-sourced) düzeltilmiş etiketlerini içerir.

**Sınıf seçimi.** Veri azlığı ve etiket belirsizliği nedeniyle `contempt`, `disgust` ve `fear` sınıfları dışarıda bırakılmış, günlük yaşamda ve ifade pratiğinde en belirgin 5 sınıf kullanılmıştır. Sınıf sırası eğitimle web arayüzünde aynıdır: `["angry", "happy", "neutral", "sad", "surprise"]`.

| İndeks | Etiket | Türkçe | Eğitim | Doğrulama | Test | Toplam |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 0 | `angry` | Kızgın | 8.000 | 1.000 | 322 | 9.322 |
| 1 | `happy` | Mutlu | 8.000 | 1.000 | 929 | 9.929 |
| 2 | `neutral` | Normal | 10.379 | 1.341 | 1.274 | 12.994 |
| 3 | `sad` | Üzgün | 8.000 | 1.000 | 449 | 9.449 |
| 4 | `surprise` | Şaşkın | 8.000 | 1.000 | 450 | 9.450 |
| | **Toplam** | | **42.379** | **5.341** | **3.424** | **51.144** |

**Ön işleme.** Tüm görüntüler 48×48 tek kanallı gri tonlamaya çevrilir ve `[0, 1]` aralığına ölçeklenir.
**Veri artırma (yalnızca eğitim).** `RandomHorizontalFlip`, `RandomAffine(10°, kaydırma 0,1, ölçek 0,9-1,1)`, `ColorJitter(parlaklık 0,3, kontrast 0,3)`.

## Model ve eğitim

Transfer öğrenmenin katkısını ölçmek için aynı veri bölünmeleriyle iki model eğitilmiştir.

| | Baseline CNN | **ResNet18 (ana model)** |
| :--- | :--- | :--- |
| Başlangıç | Sıfırdan | ImageNet (`IMAGENET1K_V1`) |
| Mimari | 3 × [Conv3×3 → BN → ReLU → MaxPool] (32-64-128) → Dropout(0,4) → Linear | ResNet18 omurgası, `Linear(512, 5)` başlığı; giriş 3 kanala çoğaltılıp **96×96**'ya bilinear yükseltilir |
| Kayıp | CrossEntropy (sınıf ağırlıklı, `label_smoothing=0,1`) | Aynı |
| Optimizasyon | 15 epoch, AdamW (`lr=2e-3`), OneCycleLR | 12 epoch, AdamW (`lr=1e-3`), OneCycleLR |
| Model seçimi | Doğrulama macro-F1 | Doğrulama macro-F1 |

Sınıf ağırlıkları ters frekansla hesaplanır: `w_c = N / (K · N_c)`. 96×96'ya yükseltme, 48×48 girdinin ResNet'in derin katmanlarında aşırı küçülmesini önler.

**ONNX dışa aktarımı.** `opset 17`, dosya boyutu 44,71 MB (44.708.567 bayt). PyTorch ile ONNX Runtime çıktıları arasındaki maksimum mutlak fark **7,15 × 10⁻⁷** olarak ölçülmüştür.

## Sonuçlar

Tüm sayılar, eğitimde ve model seçiminde kullanılmayan **3.424 görüntülük test kümesindendir.**

| Model | Doğrulama macro-F1 | Test accuracy | Test macro-F1 | Test weighted-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline CNN | 0,776 | 0,753 | 0,732 | 0,757 |
| **ResNet18** | **0,857** | **0,836** | **0,816** | **0,836** |
| Fark | +0,081 | +8,3 puan | +0,084 | +0,079 |

**ResNet18 sınıf bazlı test metrikleri**

| Sınıf | Precision | Recall | F1 | Örnek sayısı |
| :--- | :---: | :---: | :---: | ---: |
| `angry` | 0,773 | 0,792 | 0,782 | 322 |
| `happy` | 0,905 | 0,920 | 0,912 | 929 |
| `neutral` | 0,860 | 0,819 | 0,839 | 1.274 |
| `sad` | 0,667 | 0,693 | 0,680 | 449 |
| `surprise` | 0,846 | 0,882 | 0,864 | 450 |
| **Macro ortalama** | **0,810** | **0,821** | **0,816** | **3.424** |

![ResNet18 test hata matrisi](assets/confusion_matrix.png)

**Yorum.** `happy` (%92 recall) ve `surprise` (%88) belirgin geometrik değişimler (ağız ve göz açıklığı, yanak kasları) nedeniyle iyi ayrışır. En zor çift `sad` ↔ `neutral`'dır: `sad` örneklerinin yaklaşık %22'si `neutral` olarak tahmin edilir; düşük yoğunluklu üzüntü 48×48 çözünürlükte nötr ifadeye çok yakındır. Uygulamada bu durum, kullanıcıya somut mimik ipucu vererek telafi edilmeye çalışılır.

## Sınırlamalar

Bu bölüm, sonuçların nasıl yorumlanması gerektiğini açıkça belirtmek için eklenmiştir.

- **Hedef kitle doğrulaması yok.** Model metrikleri FERPlus test kümesindendir. Otizm spektrumundaki kullanıcılarla veya çocuklarla yapılmış bir doğrulama **bulunmamaktadır**; uygulamanın pratik üzerindeki etkisi test edilmemiştir.
- **Veri seti yetişkin ağırlıklıdır** ve etiketler, ifadenin dış görünüşünden üretilmiştir. Kültürel, bireysel ve nörolojik farklılıklar nedeniyle farklı ifade biçimleri düşük puan alabilir. Düşük puan "yanlış ifade" anlamına gelmez.
- **Puan, benzerliği ölçer.** Sistem içsel bir duyguyu değil, yüzün veri setindeki örneklere benzerliğini ölçer.
- **Sınıf kapsamı sınırlıdır.** `fear`, `disgust` ve `contempt` yoktur; bu duygular pratik edilemez.
- **Düşük çözünürlük.** 48×48 gri tonlama, ince mimik ayrıntılarını (özellikle `sad`) siler. Aydınlatma, gözlük, saç ve kafa açısı sonuçları etkileyebilir.
- **"Tahmin et" görselleri seçilmiştir.** Görseller, modelin doğru bildiği ve en emin olduğu test örnekleridir. Bu nedenle quiz, gerçek dünyadan daha kolaydır.
- **Mimik odağı doğrulanmış bir ölçüm değildir** (bkz. yukarıdaki not).
- **Veriler tek cihazda tutulur.** Paneldeki kayıtlar tarayıcı verisi silindiğinde kaybolur ve cihazlar arası senkronize edilmez.

## Etik, gizlilik ve sorumlu kullanım

- **Gizlilik.** Kamera görüntüsü ve yüz verisi hiçbir sunucuya gönderilmez ve saklanmaz. Yalnızca oyuncu adı, tur puanları ve odak süreleri tarayıcının `localStorage` alanında tutulur; panelden tamamen silinebilir. Çocukların gerçek tam adı yerine takma ad kullanması önerilir.
- **Tanı değildir.** Uygulama otizm veya herhangi bir durumun tanısında, taramasında ya da tedavisinde kullanılamaz.
- **Gözetim önerilir.** Özellikle çocuklar için bir yetişkinle (aile, eğitimci, terapist) birlikte kullanılmalıdır. Düşük puanlar bir başarısızlık olarak sunulmamalıdır.
- **Yarışma unsuru isteğe bağlıdır.** Puan tablosu rekabeti teşvik edebilir; bazı kullanıcılar için stres kaynağı olabileceğinden eğitimci tablonun kullanımına karar vermelidir.
- **Etki iddiası yoktur.** Bu çalışma, bir müdahalenin etkililiğini kanıtlamaz; ilerleyen çalışmalarda uzman değerlendirmesiyle test edilmesi gerekir (bkz. [Yol haritası](#yol-haritası)).

## Kurulum ve çalıştırma

**Canlı kullanım.** [https://meteefgd.github.io/duygu_tahmin/](https://meteefgd.github.io/duygu_tahmin/) adresini açın ve kamera iznini verin.

**Yerelde çalıştırma.** Kamera erişimi ve `model.onnx` yüklemesi nedeniyle `file://` yerine bir HTTP sunucusu gerekir:

```bash
git clone https://github.com/meteefgd/duygu_tahmin.git
cd duygu_tahmin

# model.onnx ve faces/ klasörü kök dizinde olmalıdır
# (eğitim not defteriyle üretilebilir)

python3 -m http.server 8000
# Tarayıcıda http://localhost:8000
```

**Modeli yeniden eğitme.**

```bash
pip install -r requirements.txt
```

[`notebooks/train_emotion_model.ipynb`](notebooks/train_emotion_model.ipynb) dosyasını Google Colab'da (T4 GPU önerilir) çalıştırın. Çıktılar: `model.onnx`, `confusion_matrix.png`, `faces.zip`. `model.onnx` ve `faces/` klasörünü repo köküne koyup commit etmeyi unutmayın; GitHub Pages yayını bunlara ihtiyaç duyar.

**Teknoloji yığını.** PyTorch, Torchvision, scikit-learn · ONNX, ONNX Runtime Web 1.18.0 (WASM) · MediaPipe Tasks Vision 0.10.14 (BlazeFace) · HTML5, CSS3, Vanilla JS · GitHub Pages.

## Depo yapısı

```text
duygu_tahmin/
├── index.html                       # Web uygulaması (oyun, panel, tarayıcı içi çıkarım)
├── model.onnx                       # Eğitilmiş ResNet18 (notebook ile üretilir, repoya eklenmeli)
├── faces/                           # "Tahmin et" modu görselleri (notebook ile üretilir)
├── notebooks/
│   └── train_emotion_model.ipynb    # Veri hazırlama, eğitim, test, ONNX dışa aktarım
├── assets/
│   └── confusion_matrix.png         # ResNet18 test hata matrisi
├── requirements.txt                 # Eğitim bağımlılıkları
├── CITATION.cff                     # Atıf bilgisi
├── LICENSE                          # MIT
└── README.md
```

## Yol haritası

- [ ] **Uzman ve kullanıcı geri bildirimi:** Eğitimci/terapist görüşleriyle arayüz ve yönergelerin iyileştirilmesi; gerekli etik izinlerle pilot çalışma.
- [ ] **Çocuk yüzlerine uyarlama:** Çocuk ifade veri setleriyle (erişim izni gerektirenler dahil) doğrulama ve ince ayar.
- [ ] **Kişiye özel eşik ve zorluk:** Mimik odağı eşiğinin ve tur süresinin kullanıcıya göre ayarlanması; kademeli zorluk.
- [ ] **8 sınıfa genişleme:** `fear`, `disgust`, `contempt` için veri artırma ve focal loss.
- [ ] **Sesli yönlendirme:** Web Speech API ile sözlü ipuçları.
- [ ] **INT8 kuantizasyon:** `model.onnx` boyutunu küçültüp mobilde yüklemeyi hızlandırma.
- [ ] **Rapor dışa aktarımı:** Panel verilerinin CSV/PDF olarak indirilmesi.

## Ekip, lisans ve atıflar

| Geliştirici | Katkı alanları |
| :--- | :--- |
| **Hamza Uludağ** | Derin öğrenme modelleme, veri hazırlama, hiperparametre optimizasyonu, performans analizi |
| **Mete Gündoğdu** | Web arayüzü ve UX, MediaPipe ve ONNX Runtime Web entegrasyonu, oyunlaştırma, canlı yayın |

**Lisans.** [MIT](LICENSE).

**Atıflar.**
- E. Barsoum, C. Zhang, C. Canton Ferrer, Z. Zhang. *Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution.* ACM ICMI, 2016. (FERPlus)
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR, 2016. (ResNet)
- MediaPipe BlazeFace, ONNX Runtime Web ve PyTorch/Torchvision kendi lisansları altındadır.
- "Tahmin et" modundaki görseller FERPlus/FER-2013 test kümesinden alınmıştır; veri seti kendi kullanım koşullarına tabidir.
