# Zor koşullar için eşik ayarı (8 Aralık)

Ayar ana videonun dört test kesitinde yapıldı (`docs/test-videolari.md`). Değişen iki değer
`config.py`'nin eşikleme bölümünde:

| Ayar | Önce | Sonra |
|---|---|---|
| `WHITE_CONTRAST_MIN` | 30 | **60** |
| `YELLOW_B_MIN` | 145 | **150** |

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
