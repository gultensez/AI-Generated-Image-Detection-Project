# Gerçek Dünya Bozulmaları Altında Yapay Zekâ Üretimi Görsel Tespiti

Dijital Görüntü İşleme dersi dönem projesi. Sadece gerçek fotoğraflar ve Stable Diffusion 1.5 görselleriyle eğitilen bir dedektör, eğitimde hiç görmediği altı üreticide (ADM, BigGAN, GLIDE, Midjourney, VQDM, Wukong) ortalama **0.972 ROC-AUC** veriyor. Hiçbir sinir ağı eğitilmiyor: dondurulmuş özellikler üzerinde üç lojistik regresyon var.

## Yöntem

Her görselden doğal çözünürlükte 256×256'lık kırpımlar alınıyor (yeniden boyutlandırma yok). Her kırpım üç koldan geçiyor:

| Kol | Özellik | Boyut |
| --- | --- | --- |
| Frekans | Radyal log genlik profili (Hann pencereli 2B FFT) | 128 |
| SigLIP 2 | `google/siglip2-base-patch16-224` görsel embedding'i | 768 |
| DINOv3 | `facebook/dinov3-vitb16-pretrain-lvd1689m`, 7. katmanın CLS token'ı ve yama token'larının ortalaması | 1.536 |

Her kol için ayrı bir lojistik regresyon eğitiliyor. Skorlar eğitim dağılımına göre z skoruna çevriliyor, sonra kollar ve kırpımlar üzerinden ortalanıyor. Final skor sıfırın üstündeyse görsel yapay zekâ üretimi sayılıyor.

## Sonuçlar

Görülmeyen 6 üreticinin ortalama ROC-AUC'si:

| Adım | AUC |
| --- | --- |
| En iyi tek özellik (DINOv3 son katman) | 0.867 |
| Skor füzyonu (frekans + SigLIP 2 + DINOv3) | 0.945 |
| + çoklu kırpım | 0.953 |
| + DINOv3 son katman yerine 7. katman | **0.972** |

JPEG dayanıklılığı (7 üreticinin ortalaması, gerçek ve sahte görseller aynı kalitede sıkıştırılmış):

| Yöntem | Temiz | 90 | 75 | 50 | 30 |
| --- | --- | --- | --- | --- | --- |
| Final yöntem | 0.965 | 0.919 | 0.900 | 0.855 | 0.784 |
| Önceki füzyon (son katman) | 0.952 | 0.891 | 0.882 | 0.837 | 0.762 |

Diğer bulgular:
- DINOv3'te genelleme 6. ve 7. katmanda zirve yapıyor, son katmanda 0.849'a düşüyor.
- JPEG ile veri artırma (0.858) ve öğrenilmiş kapılı füzyon ağı (0.779) genellemeyi düşürdü.

Tüm tablolar ve grafikler `results/` klasöründe.

## Veri

[Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage). İlk notebook veriyi Hugging Face'ten kendisi çekiyor, veri bu repoda yok.

- Eğitim: 2.000 gerçek + 2.000 SD 1.5 (`train` bölümü)
- Test: 1.000 gerçek + 7 üreticiden 500'er görsel (`validation` bölümü)
- JPEG eşitleme: orijinali JPEG olmayan kırpımlar bir kez kalite 96'da sıkıştırılıyor. Böylece model JPEG ile PNG arasındaki format farkını öğrenemiyor.

## Notebook'lar ve çalıştırma sırası

Hepsi Google Colab'da T4 GPU ile çalışıyor. Ara dosyalar Google Drive'da `MyDrive/dip_project/` altına kaydediliyor ve her notebook bir öncekinin çıktılarını kullanıyor, bu yüzden sıra önemli.

| # | Notebook | Ne yapıyor |
| --- | --- | --- |
| 1 | `yeni_gun1_veri_ve_ozellikler.ipynb` | Veriyi çeker, ön işler, frekans, doku, CLIP, DINOv2, SigLIP 2 ve DINOv3 özelliklerini çıkarır |
| 2 | `kirpma_vs_tam_gorsel.ipynb` | Kırpma ile tam görseli karşılaştırır |
| 3 | `ana_deneyler.ipynb` | Füzyon yöntemleri, JPEG ile veri artırma, kapılı füzyon ağı; JPEG özelliklerini çıkarır |
| 4 | `coklu_kirpim.ipynb` | Test kırpım ızgarası ve çoklu kırpım değerlendirmesi |
| 5 | `ara_katmanlar.ipynb` | DINOv3'ün 13 katmanının analizi ve JPEG dayanıklılığı |
| 6 | `demo.ipynb` | Final yöntemle Gradio web demosu |

`eski/` klasöründeki notebook'lar projenin vize aşamasına ait. Final sonuçlarda kullanılmıyor.

### Hugging Face erişimi

DINOv3 erişim onayı gerektiren (gated) bir model. Hugging Face'te model sayfasından erişim iste, sonra token'ı Colab'da **Secrets** bölümüne `HF_TOKEN` adıyla ekle. Token'ı asla koda yazma.

## Demo

`demo.ipynb` bir `gradio.live` bağlantısı veriyor. Arayüzde şunlar var:
- Yapay zekâ / gerçek kararı ve final skor
- Her kolun ayrı skoru
- Görselin radyal frekans profili, eğitimdeki gerçek ve SD 1.5 ortalamalarıyla birlikte
- Kırpım bazında skorlar
- Sıkıştırmanın etkisini canlı gösteren bir JPEG kaydırıcısı

## Sınırlılıklar

- Ağır JPEG tüm skorları "gerçek" tarafına kaydırıyor. Sıralama korunduğu için AUC fazla düşmüyor, ama sabit bir karar eşiği bozuluyor.
- Sadece tek bir eğitim üreticisi (SD 1.5) ve tek bir veri ailesi kullanıldı.
- Katman seçiminde, eğitim verisindeki çapraz doğrulama 5 ile 11. katmanlar arasında doydu.

## Gereksinimler

`transformers`, `datasets`, `torch`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `Pillow`, `gradio`. Her notebook'un ilk hücresi eksik olanları kuruyor.
