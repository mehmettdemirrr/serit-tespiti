# Ana video ve test kesitleri

Videolar git'e girmez; ortak Drive'daki `data/` klasöründe durur. Bu dosya hangi videoyu
neden seçtiğimizi ve kesitlerin nasıl üretildiğini kayda geçirir (rapora da girecek).

## Ana video önerisi: Udacity "Advanced Lane Finding" videoları

Kaynak: <https://github.com/udacity/CarND-Advanced-Lane-Lines> (MIT lisansı; raporda
kaynak olarak anılacak).

| Dosya (repoda) | Bizde | Neden |
|---|---|---|
| `project_video.mp4` | `data/yol.mp4` | Ana video. 1280×720, otoyol; hafif viraj, açık renkli beton ve ağaç gölgesi olan kısımlar var. `config.py`'deki kaba perspektif noktaları zaten bu kameraya göre (585, 460) – (695, 460) – (1126, 720) – (204, 720). |
| `challenge_video.mp4` | `data/zor_golge.mp4` | Köprü altı gölge, asfalt yamaları ve aşınmış çizgiler: "zor koşullar" kesiti. |
| `harder_challenge_video.mp4` | `data/zor_viraj.mp4` | Keskin virajlar, yoğun gölge ve güneş patlaması. Yalnızca "nerede bozuluyor" örnekleri için; tam başarı beklemiyoruz. |
| `test_images/straight_lines1.jpg`, `straight_lines2.jpg` | `data/duz_yol_1.jpg`, `data/duz_yol_2.jpg` | Aynı kameradan **düz yol** kareleri: perspektif noktalarını bunların üstünde seçiyoruz. |
| `camera_cal/` | `data/camera_cal/` | Satranç tahtası görüntüleri. Planda "kalibrasyon görüntüsü bulunursa `cv2.calibrateCamera` ile eklenir" demiştik; bu klasör o koşulu sağlıyor. İsteğe bağlı, ortak karar. |

İndirme: GitHub sayfasında dosyaya tıklayıp "Download raw file". Videoları `data/` altına
yukarıdaki adlarla koyun.

## Test kesitleri

Plan dört koşul istiyor: düz yol, viraj, gölge/ışık değişimi, aşınmış çizgi. Kesitler
`video_io` ile kesilir (saniye cinsinden):

```powershell
python -m lane.video_io bilgi data/yol.mp4
python -m lane.video_io kesit data/yol.mp4 data/kesit_golge.mp4 --bas 20 --son 26
```

Kesit sınırlarını bulmak için videoyu saniyede bir kare olarak dışa aktarıp bakmak en hızlısı
(25 fps için `--adim 25`):

```powershell
python -m lane.video_io kareler data/yol.mp4 outputs/kareler --adim 25
```

| Kesit | Kaynak | Aralık | Durum |
|---|---|---|---|
| `data/kesit_duz.mp4` | `yol.mp4` | çizgilerin en düz olduğu ~6 sn | kareler dışa aktarılınca seçilecek |
| `data/kesit_viraj.mp4` | `yol.mp4` | virajın en belirgin olduğu ~6 sn | kareler dışa aktarılınca seçilecek |
| `data/kesit_golge.mp4` | `yol.mp4` | açık renkli beton + ağaç gölgesi; birçok çalışmanın sorunlu bulduğu 22–26 sn çevresi | sınırlar karelere bakılarak doğrulanacak |
| `data/kesit_asinmis.mp4` | `zor_golge.mp4` | aşınmış/kesik çizgi ve asfalt yaması olan ~6 sn | kareler dışa aktarılınca seçilecek |

Kesitler seçilince bu tablo gerçek saniyelerle güncellenir; değerlendirmede (her 10. kare
etiketlenir) aynı kesitler kullanılır.

## Perspektif noktaları

Düz yol karesinde, şerit çizgilerinin üstüne seçilir:

```powershell
python -m lane.perspective sec data/duz_yol_1.jpg
python -m lane.perspective kontrol data/duz_yol_1.jpg
```

`sec` sol çizgiye 2, sağ çizgiye 2 tıklama ister ve `config.py`'ye yapıştırılacak
`PERSPECTIVE_SRC` satırını yazar. `kontrol` kuş bakışında çizgilerin dikey olup olmadığını
ve aradaki genişliğin `LANE_WIDTH` ile farkını raporlar; `lane_fit.py`'nin hatalı kare
kontrolü bu genişliği bekler (±%25).
