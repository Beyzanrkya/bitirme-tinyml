# TinyML ile Gerçek Zamanlı Arıza Tespiti (Kestirimci Bakım)

ESP32-S3 + ADXL345 üzerinde, buluta veri göndermeden fan/motor arızası tespiti.

## Klasörler
| Yol | İçerik |
|---|---|
| `data/raw/cwru/` | CWRU rulman veri seti (.mat) |
| `data/kendi/` | Kendi fan düzeneğimizden toplanan veri (Aşama 5) |
| `src/ilk_analiz.py` | Aşama 1 — zaman/FFT grafikleri |
| `src/ilk_model.py` | Aşama 2 — öznitelik çıkarma + Random Forest (ideal vs ADXL345) |
| `src/yuk_testi.py` | Aşama 2 — 0 HP'de eğit, 1-3 HP'de test |
| `src/kucuk_ag.py` | Aşama 3 — küçük sinir ağı + int8 nicemleme |
| `src/noron_deneyi.py` | Aşama 3 — nöron sayısı deneyi (3 tohum) |
| `src/cpp_dogrula.py` | Aşama 4 — C++ öznitelikleri = Python öznitelikleri mi? |
| `src/modeli_c_ye_cevir.py` | Aşama 4 — .tflite → `firmware/esp32/src/model_veri.h` |
| `src/veri_topla.py` | Aşama 5 — ESP32'den etiketli ham veri kaydı |
| `firmware/ortak/ozellik.h` | Öznitelik çıkarma (C++), PC ve ESP32 ortak |
| `firmware/esp32/` | PlatformIO projesi (ESP32-S3) |
| `models/` | Eğitilmiş modeller + normalizasyon değerleri |
| `results/` | Grafikler ve ara çıktılar |

## Kurulum
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
Veri seti büyük olduğu için depoda yok. [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter)
sayfasından 12 kHz sürücü tarafı (DE) kayıtlarını indirip `data/raw/cwru/` içine koy:
97–100, 105–108, 118–121, 130–133 (`.mat`). `cpp_dogrula.py` için ayrıca `g++` gerekir.

## Sık kullanılan komutlar (src klasöründen)
```
..\.venv\Scripts\python kucuk_ag.py          # modeli yeniden eğit
..\.venv\Scripts\python cpp_dogrula.py       # C++ = Python kontrolü
..\.venv\Scripts\python modeli_c_ye_cevir.py # modeli firmware'e göm
```
ESP32 (firmware\esp32 klasöründen):
```
..\..\.venv\Scripts\pio run                  # derle
..\..\.venv\Scripts\pio run -t upload        # karta yükle
..\..\.venv\Scripts\pio device monitor       # sonuçları izle
```

## Kablolama (ADXL345 GY-291 → ESP32-S3, SPI)
VCC→3V3, GND→GND, CS→GPIO10, SDA→GPIO11, SCL→GPIO12, SDO→GPIO13
