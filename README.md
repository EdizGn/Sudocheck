# Kamera Tabanlı Sudoku Tanıma, Cevap Kontrolü ve AR Çözüm (CENG471 Dönem Projesi)

Fotoğraftan veya webcam görüntüsünden Sudoku ızgarasını bulan, rakamları (basılı / el yazısı) okuyan, bulmacayı çözen, kullanıcının el yazısıyla yazdığı cevapları kontrol eden ve sonucu gerçek zamanlı olarak kağıdın üzerine yansıtan sistem.

Proje tanımı: [proje_tanimi.md](proje_tanimi.md) · Rapor: [rapor/report.md](rapor/report.md)

> **Durum:** kod ve deneyler tamam. Raporda açık kalan yerler `[TO FILL]` / `[TO CONFIRM]` ile işaretli (öğrenci numaraları, öğrenme çıktıları, görev dağılımının onayı, kendi fotoğraflarımızla test). Sunum henüz hazırlanmadı.

## Kurulum

Python 3.10+ gerekir. Proje klasöründe:

```powershell
py -3 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

Veri seti (Wicht & Hennebert, CC-BY-4.0) `data/sudoku_dataset` klasörüne indirilmiş olmalı:

```powershell
git clone --depth 1 https://github.com/wichtounet/sudoku_dataset.git data/sudoku_dataset
```

Depoda yalnızca CNN ve template modelleri bulunur; uygulama varsayılan olarak CNN kullandığı için eğitim yapmadan çalışır. HOG+SVM modelleri büyük olduğundan eklenmedi: `--recognizer hog_svm` ve `scripts\evaluate.py` için önce `scripts\build_cells.py` ve `scripts\train.py` çalıştırılmalıdır.

## Kullanım

| Ne | Komut |
|---|---|
| Webcam ile canlı AR | `.venv\Scripts\python scripts\app.py` |
| Video dosyası | `.venv\Scripts\python scripts\app.py --source video.mp4 --save cikti.mp4` |
| Tek fotoğraf | `.venv\Scripts\python scripts\app.py --source foto.jpg` |
| Aşama aşama görsel | `.venv\Scripts\python scripts\demo.py foto.jpg` |

Uygulama tuşları: `q`/`ESC` çıkış, `m` mod değiştir (çöz / kontrol et / ikisi), `p` işlem aşamalarını yanda göster, boşluk görüntüyü dondur, `r` bulmacayı unut, `d` kıvrık sayfa düzeltmeyi aç/kapat, `s` kare kaydet.

Cevap çerçeveleri: yeşil doğru, kırmızı yanlış (köşede doğru rakam), turuncu kontrol edilemiyor (okunan ipuçları tek bir çözüm vermiyor).

Webcam yoksa denemek için: `scripts\make_test_video.py` veri setindeki bir fotoğraftan hareketli, ışığı değişen bir "el kamerası" videosu üretir (`results/test_video.mp4`).

## Deneyleri yeniden üretme

Sırayla:

1. `scripts\build_cells.py`: veri setindeki her ızgarayı bulur, etiketlerle aynı yöne çevirir, 81 hücreyi 28×28 rakam görüntüsüne çevirir (`data/cells_*.npz`).
2. `scripts\train.py`: template matching, HOG+SVM ve CNN'i eğitir ve karşılaştırır (`models/`, `results/recognition.*`). `--val` ile epoch sayısı ayrılmış eğitim bulmacalarında seçilir (`results/validation.json`).
3. `scripts\eval_grid.py`: 4 aydınlatma düzeltme × 4 eşikleme × 3 ızgara bulma yöntemi karşılaştırması (`results/grid_detection.*`).
4. `scripts\evaluate.py`: uçtan uca test (ızgara bulma oranı, hücre doğruluğu, tam ızgara doğruluğu, basılı/el yazısı ayrımı, cevap kontrolü, FPS) (`results/end_to_end.*`). Hız, boş bir makinede `--speed` ile ayrıca ölçülür.
5. `scripts\robustness.py`: ışık, bulanıklık, gürültü, açı ve sayfa kıvrımı testleri (`results/robustness.*`).
6. `scripts\eval_video.py`: canlı moddaki okuma birleştirmenin etkisi, benzetilmiş 16 videoda (`results/video.*`).
7. `scripts\app.py --source results\test_video.mp4 --no-show --stats results\app_speed.json`: uygulamanın kare hızı.
8. `scripts\make_figures.py`: rapor grafikleri.

Raporun PDF'i: `.venv\Scripts\python -m pip install markdown`, sonra `.venv\Scripts\python scripts\build_report.py` (`rapor/report.pdf`).

Birim testleri (veri seti ve kamera gerekmez): `.venv\Scripts\python -m unittest discover tests`

## Klasör yapısı

```
sudoku/            kütüphane
  preprocess.py    aydınlatma düzeltme (bölme / top-hat / CLAHE), eşikleme (Otsu, adaptif ortalama,
                   adaptif Gauss, Sauvola), morfolojik temizlik
  grid.py          kontur ve Hough ile ızgara bulma, ızgara skoru, perspektif düzeltme,
                   kıvrık sayfa düzeltme (dewarping), hücre çıkarma
  cells.py         hücreden rakam ayırma ve 28x28 normalizasyon, mürekkep rengi öznitelikleri
  recognizers.py   template matching, HOG+SVM, CNN (rakam + basılı/el yazısı başlığı)
  solver.py        backtracking çözücü (MRV), tanıma hatası düzeltme, cevap kontrolü
  pipeline.py      uçtan uca okuma + AR çizimi
  tracking.py      video: okumaları kareler arasında birleştirme, ızgara takibi
scripts/           uygulama, eğitim ve değerlendirme scriptleri
tests/             birim testleri
models/            eğitilmiş modeller
results/           tablolar, grafikler, demo görselleri
rapor/             rapor
```

## Görev dağılımı

- **Ediz:** ön işleme ve ızgara çıkarma (`preprocess.py`, `grid.py`, `cells.py`), dayanıklılık testleri (`robustness.py`, `eval_grid.py`).
- **Kerim Emre:** rakam tanıma ve uygulama (`recognizers.py`, `solver.py`, `pipeline.py`, `tracking.py`, `app.py`).
- **Ortak:** veri, literatür, rapor, sunum.
