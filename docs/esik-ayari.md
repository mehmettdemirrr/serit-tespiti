# Zor koşullar için eşik ayarı

Son değerler (`config.py`, eşikleme bölümü):

| Ayar | Başlangıç | 8 Aralık (4 kesit) | 13 Aralık (5 kesit, son) |
|---|---|---|---|
| `WHITE_CONTRAST_MIN` | 30 | 60 | **50** |
| `YELLOW_B_MIN` | 145 | 150 | **150** |

İlk ayar ana videonun dört kesitinde yapıldı (aşağıda, "8 Aralık"). Aşınmış çizgi kesiti
eklenince 60'ın soluk çizgiyi kaybettirdiği görüldü ve eşik beş kesitin hepsine göre yeniden
seçildi ("13 Aralık: ortak eşik").

# 8 Aralık: beton gürültüsü

## Sorun

Panelde açık renkli beton üstünde renk maskesi gürültülüydü (`kesit_isik`, `kesit_golge`).
Kuş bakışında, hattın bulduğu çizgilerden ±%3 genişlik uzakta kalan ikili pikseller
"gürültü" sayıldı:

- Asfaltta (`kesit_duz`) kare başına ~800 gürültü pikseli, betonda 11–13 bin.
- Gürültünün çoğu beyaz maskesinden geliyordu (betonda kare başına ~15 bin), sarıdan
  ~4 bin, kenar maskesinden ~800.

Nedeni beyaz maskesindeki "çevresinden parlak" koşulu: top-hat farkı betonun dokusunda
ortanca 36, çizgilerde 63–83. Eşik 30 olunca betonun dokusu eşiğin hemen üstünde kalıyordu.
Sarıda zeminin LAB b değeri ortanca 126–132, en fazla ~144; sarı çizgininki ortanca
162–175.

## Yöntem

1. Mevcut ayarlarla her kesitten 50 kare için hattın çizgileri referans alındı (panelde gözle
   doğru oldukları görüldü).
2. Her aday ayar için ölçüldü: gürültü (referanstan uzak pikseller), isabet (referans çizgi
   boyunca 24 satırın kaçında piksel var; sağdaki kesik çizginin boşlukları yüzünden en fazla
   ~%75), tüm kesit boyunca geçerli kare oranı, şerit genişliğinin kareden kareye standart
   sapması (planın "tutarlılık" ölçütü) ve sıçrama sayısı (planın "süreklilik" ölçütü).
3. `WHITE_CONTRAST_MIN` 30–60, `YELLOW_CONTRAST_MIN` 12–20, `YELLOW_B_MIN` 145–150 tarandı.

## Sonuç

| Kesit | Gürültü (px/kare) önce → sonra | İsabet önce → sonra | Genişlik std (px) önce → sonra |
|---|---|---|---|
| düz | 797 → 91 | %75 → %71 | 9.3 → 7.8 |
| viraj | 2182 → 1516 | %76 → %71 | 9.7 → 9.8 |
| ışık (beton) | 13410 → 1723 | %73 → %64 | 18.7 → 10.3 |
| gölge (beton) | 10975 → 3648 | %72 → %66 | 25.6 → 16.6 |

- Dört kesitte de karelerin %100'ünde geçerli şerit var, sıçrama yok (önce de yoktu).
- Bütün `yol.mp4` (1260 kare): geçersiz kare 0, sıçrama 0; şerit genişliği std 16.2 → 13.0 px.
- Bedeli: çizgi kenarlarındaki zayıf pikseller de elendiği için isabet 4–9 puan düştü; hattın
  sonucu bundan etkilenmedi.
- `zor_viraj.mp4`'te şerit gösterilen kare oranı %48 → %46 (ölçüm farkı düzeyinde).

## Bilinen sınırlama: beton geçişlerinde "takip"

`yol.mp4`'te 15 karede (21–24 ve 39–40. sn) hat o karenin şeridini reddedip önceki karelerin
şeridiyle devam ediyor (yöntem "takip"). Bu karelerin hepsinde ret nedeni aynı: kuş bakışında
şerit uzak kısımda 800–930 px genişliyor (beklenen 640). Eşikleme temiz; neden yolun eğiminin
köprü ve beton geçişlerinde değişmesi. Sabit perspektif yamuğu bu anlarda çizgileri yukarıda
açıyor. Eşik ayarıyla düzelmez ve düzeltilmesi de gerekmez: takip doğru şeridi gösteriyor.
Rapora sınırlama olarak yazılabilir.

## Yeniden yapmak için

```powershell
python -m lane.threshold ayar data/kesit_isik.mp4 --kare 60
python -m lane.debug_panel --input data/kesit_isik.mp4
```

# 13 Aralık: ortak eşik

Aşınmış çizgi kesiti (`kesit_asinmis`, zor_golge 6–12 sn) 8 Aralık ayarından sonra eklendi.
`WHITE_CONTRAST_MIN = 60` ile bu kesitte sağdaki soluk kesik çizgiden çoğu karede yeterli
piksel kalmıyordu: 42 karede o karenin şeridi reddedildi ("takip"), 6 karede hiç şerit
gösterilemedi. (Yapay karede çizgi zeminden 30–50 ton parlakken 60'ın çizgiyi tamamen
kaybettirdiğini Mehmet gösterdi.)

Seçenekler: tek ortak eşik ya da zor_golge/kesit_asinmis için ayrı eşik. Ölçüt olarak
`lane.degerlendirme`'nin değerleri kullanıldı. "Ham sıçrama", her karenin kendi
(yumuşatmasız) tespitinde şerit merkezinin bir önceki kareye göre kare genişliğinin
%2'sinden fazla kaymasıdır. Genişlik std'ye "takip" kareleri katılmaz.

### Beş kesit

| Eşik | Işık: takip / yok / genişlik std | Gölge: takip / ham sıçrama / std | Aşınmış: yok / takip / ham sıçrama |
|---|---|---|---|
| 30 | 9 / 0 / 17.8 | 8 / 1 / 23.9 | 1 / 8 / 0 |
| 40 | 11 / 1 / 17.8 | 10 / 0 / 18.5 | 1 / 4 / 0 |
| 45 | 10 / 1 / 15.0 | 9 / 1 / 17.5 | 0 / 1 / 0 |
| **50** | **11 / 1 / 12.0** | **9 / 0 / 17.1** | **0 / 0 / 1** |
| 55 | 6 / 0 / 10.7 | 8 / 2 / 16.6 | 0 / 5 / 3 |
| 60 | 6 / 0 / 10.2 | 9 / 1 / 16.4 | 6 / 42 / 7 |

Düz ve viraj kesitlerinde bütün eşiklerde takip, yok ve sıçrama 0; genişlik std 7.7–9.9 px.

### Tam videolar

| Eşik | `yol.mp4` (1260 kare) | `zor_golge.mp4` (484 kare) |
|---|---|---|
| 45 | 19 takip, 1 yok, std 13.4 | %91 gösterilen, std 25.2 |
| **50** | **19 takip, 0 yok, std 12.8** | **%86 gösterilen, std 20.6** |
| 60 | 15 takip, 0 yok, std 12.8 | %81 gösterilen, std 14.0 |

`zor_viraj.mp4` bütün eşiklerde karelerin yaklaşık yarısında şerit gösteremiyor.

### Karar: ortak 50

- Aşınmış çizgide 45 kadar iyi (takip 42 → 0, yok 6 → 0), betonda 60'a yakın; 45 betonda
  belirgin şekilde oynak (ışık std 15.0, zor_golge std 25.2).
- Ana videonun tamamında 60'tan farkı küçük (takip 15 → 19, genişlik std aynı).
- Bütün videolarda tek eşik: proje tek bir yöntemin farklı koşullarda nasıl çalıştığını
  ölçüyor. Videoya özel perspektif kameranın farklı açısıyla açıklanıyor; videoya özel eşik
  ise değerlendirme kesitine göre ayar yapmak olurdu.
- Bedeli: ışık kesitinde takip 6 → 11 ve bir karede şerit gösterilemiyor; beton
  kesitlerinde genişlik std biraz artıyor (10.2 → 12.0, 16.4 → 17.1).
