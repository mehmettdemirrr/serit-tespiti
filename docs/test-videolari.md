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

Plan üç koşul istiyor: düz yol, viraj, gölge/ışık değişimi. Dördü de ana videodan
(`yol.mp4`, 25 fps) kesildi; her biri 6 sn, 150 kare. Değerlendirmede her 10. kare
etiketlenir: kesit başına 15 kare, toplam 60. İkimiz ikişer kesit etiketleriz.

| Kesit | Aralık (`yol.mp4`) | İçerik | Hat (ilk çalıştırma) |
|---|---|---|---|
| `data/kesit_duz.mp4` | 13–19 sn | düz yol, eğrilik ≈ 0 | 150/150 karede geçerli şerit |
| `data/kesit_viraj.mp4` | 4–10 sn | sola hafif viraj, sağda araç | 150/150 |
| `data/kesit_isik.mp4` | 20–26 sn | asfalttan açık renkli betona geçiş, ağaç gölgesi | 150/150 |
| `data/kesit_golge.mp4` | 38–44 sn | ağaç gölgeleri, tekrar açık renkli beton | 150/150 |

"Geçerli" = hattın hatalı kare kontrolünden geçti; doğru olup olmadığını etiketleme
gösterecek. Bütün videoda yalnızca 21–24 ve 39–40. saniyelerde 15–18 karede hat o karenin
şeridini reddedip önceki karelerin şeridiyle devam ediyor (yöntem "takip", beton
geçişlerinde yol eğiminin değişmesi; ayrıntı `docs/esik-ayari.md`). Kesitler bu yüzden o
bölümleri içeriyor.

Kesitleri yeniden üretmek için:

```powershell
python -m lane.video_io kesit data/yol.mp4 data/kesit_duz.mp4 --bas 13 --son 19
python -m lane.video_io kesit data/yol.mp4 data/kesit_viraj.mp4 --bas 4 --son 10
python -m lane.video_io kesit data/yol.mp4 data/kesit_isik.mp4 --bas 20 --son 26
python -m lane.video_io kesit data/yol.mp4 data/kesit_golge.mp4 --bas 38 --son 44
```

Etiketleme panelleri ve tablosu (her 10. kare):

```powershell
python -m lane.debug_panel --input data/kesit_golge.mp4
```

### Zor videolar (kesit değil, "nerede bozuluyor" örnekleri)

- `zor_golge.mp4` (challenge_video, 29.97 fps): köprü altı gölgesi (4–5 sn), koyu/açık
  asfalt yaması sınırı, soluk kesik çizgiler. **Kamera açısı ana videodan farklı:** ana
  video için ölçülen yamuk bu videoya oturmuyor; düz yol kuş bakışında kıvrılıyor, şerit
  dar görünüyor. Hat bu yüzden bu videoda neredeyse hiç şerit bulamıyor; bu videoyu
  kullanacaksak ona ayrı perspektif noktaları gerekir.
- `zor_viraj.mp4` (harder_challenge_video): keskin virajlar, ormanda sert gölge, güneş
  patlaması (27–28, 33–36 sn). Hat karelerin yaklaşık yarısında bulamıyor.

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

### Sonuç (7 Aralık)

`data/duz_yol_1.jpg` ve `duz_yol_2.jpg` üzerinde sol (sarı) ve sağ (beyaz) çizgiye satır
satır doğru uyduruldu; çizgiler doğrudan en fazla 1.6 px sapıyor (lens bozulması bu
bölgede ihmal edilebilir). Yamuk iki resmin ortalamasından çıkarıldı:

| | Eğiklik (kuş bakışı) | Genişlik (beklenen 640 px) | Sonuç |
|---|---|---|---|
| Kaba noktalar | 38–40 px | alt 629–633, üst 695–696 (%9 sapma) | AYAR GEREK |
| Ölçülen noktalar | 9–10 px | alt 639–643, üst 650–653 (%2 sapma) | UYGUN |

`PERSPECTIVE_SRC = ((0.455, 0.639), (0.548, 0.639), (0.867, 1.000), (0.165, 1.000))`
