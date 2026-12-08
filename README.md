# Şerit Tespiti

Gerçek bir yol videosunda şerit çizgilerini bulan, yolu kuş bakışı görünüme çeviren ve iki
şerit arasındaki alanı orijinal videoya boyayan sistem. Görüntü İşleme dersi projesi;
ön rapordaki altı aşama MATLAB yerine Python + OpenCV ile gerçekleniyor.

## Kurulum

Python 3.11 gerekir.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

```powershell
python main.py --input data/yol.mp4 --output outputs/sonuc.mp4
```

Testler:

```powershell
pytest
```

Gerçek video gelmeden denemek için yapay yol videosu (`outputs/yapay.mp4`):

```powershell
python -m lane.synthetic
python main.py --input outputs/yapay.mp4 --output outputs/sonuc.mp4
```

Tek karede bütün ara çıktılar (`outputs/deneme/`):

```powershell
python -m lane.pipeline data/yol.mp4 --kare 100
```

Test kesiti kesmek ve kareleri dışa aktarmak:

```powershell
python -m lane.video_io kesit data/yol.mp4 data/viraj.mp4 --bas 12 --son 20
python -m lane.video_io kareler data/viraj.mp4 outputs/kareler --adim 10
```

Sonuç, 8 panelli ara çıktı ve karşılaştırma videoları tek komutla (`outputs/yol/`);
her 10. karenin paneli ve boş bir `etiketler.csv` değerlendirme için `outputs/yol/etiket/`
altına yazılır:

```powershell
python -m lane.debug_panel --input data/yol.mp4
python -m lane.debug_panel --input data/kesit_golge.mp4 --ara-adim 25   # + her 25. karede tüm ara çıktılar
python -m lane.debug_panel --input data/yol.mp4 --kare 600              # tek karenin paneli
```

Perspektif noktalarını seçmek ve denetlemek (düz yol karesinde), eşikleri canlı ayarlamak:

```powershell
python -m lane.perspective sec data/duz_yol_1.jpg
python -m lane.perspective kontrol data/duz_yol_1.jpg
python -m lane.threshold ayar data/kesit_golge.mp4 --kare 50
python -m lane.roi data/yol.mp4 --kare 600
```

Planın üç ölçütü (doğruluk, tutarlılık, süreklilik) test kesitleri için tek tabloda
(`outputs/degerlendirme.md`):

```powershell
python -m lane.degerlendirme data/kesit_duz.mp4 data/kesit_viraj.mp4 data/kesit_isik.mp4 data/kesit_golge.mp4 data/kesit_asinmis.mp4
```

Hangi videoyu kullandığımız ve test kesitleri: `docs/test-videolari.md`; eşik ayarı:
`docs/esik-ayari.md`.

## İşlem hattı

| # | Aşama | Modül | Sorumlu |
|---|-------|-------|---------|
| 1 | Kare okuma / yazma | `video_io.py`, `pipeline.py` | Mehmet |
| 2 | Eşikleme (HLS/LAB renk + Sobel) | `threshold.py` | Semih |
| 3 | ROI maskesi | `roi.py` | Semih |
| 4 | Kuş bakışı | `perspective.py` | Semih |
| 5 | Şerit modeli (kayan pencere + polyfit) | `lane_fit.py` | Mehmet |
| 6 | Geri çizme | `overlay.py` | Mehmet |
| 7 | 8 panelli çıktı, karşılaştırma videosu | `debug_panel.py` | Semih |
| — | Ayarlar | `config.py` | Ortak |

## Klasör yapısı

```
serit-tespiti/
├── data/          # videolar (git'e eklenmez, ortak Drive klasöründe)
├── notebooks/     # denemeler: isim_konu.ipynb
├── src/lane/      # teslim edilecek kod
├── tests/         # pytest testleri
├── outputs/       # sonuç videoları ve ara kareler (git'e eklenmez)
├── report/
├── main.py
└── requirements.txt
```

## Çalışma düzeni

- `main` dalı her zaman çalışır durumda kalır.
- Her görev kendi dalında gelişir (`semih/threshold`, `mehmet/lane-fit`); `main`'e pull
  request ile girer ve diğer kişi kısaca bakar.
- Ayarlanabilir her sayı `src/lane/config.py` içindedir.
- Görüntüler BGR sırasıyla taşınır; ikili görüntüler 0/1 değerli `uint8`'dir.
- Her modülde `if __name__ == "__main__":` altında tek kare üzerinde çalışan kısa bir deneme
  bulunur: `python -m lane.<modül>`.
- Notebook'ta bulunan bir yöntem kalıcı hale gelince `src/lane/` içine taşınır.
