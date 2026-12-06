# Arayüz sözleşmesi

Hat iki yarıya bölünür ve iki yarı yalnızca aşağıdaki arayüzlerle konuşur. Semih kareden
kuş bakışı ikili görüntüye kadar olan kısmı (aşama 2–4) ve paneli, Mehmet kare okumayı,
şerit modelini ve geri çizmeyi (aşama 1, 5, 6) yazar. İki yarı 4. adımdaki kuş bakışı
ikili görüntüde buluşur.

```
kare (BGR) ─► threshold ─► roi ─► perspective.warp ─► lane_fit ─► overlay ─► sonuç kare
               Semih       Semih     Semih            Mehmet      Mehmet
                                                  pipeline.py (Mehmet) hepsini sırayla çağırır
                                                  FrameResult ─► debug_panel (Semih)
```

## Ortak kurallar

- Görüntüler OpenCV'nin **BGR** sırasıyla taşınır, renkli görüntüler `H×W×3 uint8`.
- İkili görüntüler **0/1 değerli `uint8`**, `H×W`. Göstermek için 255 ile çarpılır.
- Boyutlar OpenCV sırasıyla `size = (genişlik, yükseklik)`; NumPy `shape = (yükseklik, genişlik)`.
- Kuş bakışı görüntü, kameradaki kareyle aynı boyuttadır.
- Ayarlanabilir her sayı `config.py`'dedir. Noktalar kare boyutuna göre oran olarak yazılır.
- Fonksiyonlar girdisini değiştirmez; yeni dizi döner.
- İmza değişikliği diğer kişiye haber verilmeden yapılmaz. Değişirse
  `tests/test_sozlesme.py` de aynı PR'da güncellenir.

## Modüller

| Modül | Sorumlu | Arayüz | Girdi → Çıktı |
|-------|---------|--------|---------------|
| `video_io.py` | Mehmet | `read_frames(path)`, `VideoWriter(path, fps, size)`, `export_frames(...)` | video dosyası ↔ BGR kareler |
| `threshold.py` | Semih | `threshold(frame)`, `threshold_parts(frame)` | BGR kare → 0/1 ikili (renk, kenar, birleşim) |
| `roi.py` | Semih | `roi_vertices(shape)`, `roi_mask(shape)`, `apply_roi(binary)` | 0/1 ikili → yalnızca yol bölgesi kalmış 0/1 ikili |
| `perspective.py` | Semih | `PerspectiveTransform(size)` → `.M`, `.Minv`, `.warp(img)`, `.unwarp(img)` | herhangi bir görüntü ↔ kuş bakışı |
| `lane_fit.py` | Mehmet | `fit_lanes(binary_warped, prev=None)` → `LaneFit` | kuş bakışı 0/1 ikili → katsayılar + geçerlilik |
| `overlay.py` | Mehmet | `draw_lane(frame, fit, Minv)` | orijinal kare + katsayılar → boyanmış kare |
| `pipeline.py` | Mehmet | `LanePipeline(size).process(frame)` → `FrameResult` | kare → sonuç + tüm ara çıktılar |
| `debug_panel.py` | Semih | `make_panel(result)`, `side_by_side(original, output)` | `FrameResult` → 8 panelli görüntü |

### `LaneFit`

| Alan | Tip | Anlamı |
|------|-----|--------|
| `left`, `right` | `ndarray[3]` veya `None` | `x = a·y² + b·y + c` katsayıları; `y` kuş bakışındaki piksel satırı |
| `valid` | `bool` | iki şerit de bulundu ve genişlik/paralellik kontrolünden geçti |
| `method` | `str` | `"pencere"` (kayan pencere), `"onceki"` (önceki eğrinin çevresi), `"takip"` (bu kare hatalı, önceki karelerin sonucu kullanıldı), `"yok"` |
| `reason` | `str` | kare neden hatalı sayıldı (ör. `"sağ şerit bulunamadı"`); sorun yoksa boş |
| `left_px`, `right_px`, `windows` | — | yalnızca çizim için: şeride atanan pikseller ve kayan pencereler |

Videoda `fit_lanes` doğrudan değil, `LaneTracker().update(binary_warped)` üzerinden
çağrılır: önceki kareye göre arar, son 5 geçerli karenin ortalamasını verir, hatalı
kareyi ayıklar. Ayarları `config.py`'nin "Kareler arası takip" bölümünde.

**Semih için not:** Hatalı kare kontrolü, kuş bakışında iki şerit arasının
`PERSPECTIVE_DST` dikdörtgeninin genişliği kadar olmasını bekler. Bu yüzden
`PERSPECTIVE_SRC` noktaları düz bir yol karesinde şerit çizgilerinin üstüne seçilmeli.

### `FrameResult`

8 panelli görünümün tek girdisi. Alanlar: `index`, `frame`, `color_mask`, `edge_mask`,
`binary`, `roi_binary`, `warped`, `warped_binary`, `lane_vis`, `fit`, `output`
(tipler `pipeline.py` içinde).

## Geçici gövdeler

Hattın 4 Aralık'ta uçtan uca çalışması için Semih'in `threshold.py`, `roi.py` ve
`perspective.py` dosyalarında **GEÇİCİ** diye işaretli basit sürümler var. Semih kendi
dalında bu gövdeleri değiştirir; imzalar aynı kaldığı sürece hattın geri kalanına
dokunmak gerekmez. `tests/test_sozlesme.py` her sürümün sözleşmeye uyduğunu denetler.
