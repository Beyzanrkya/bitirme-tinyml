"""AŞAMA 4b — .tflite modeli ve normalizasyon sayılarını ESP32'nin anlayacağı C dosyasına çevir.

ESP32'de dosya sistemi kullanmıyoruz; model, programın içine sabit bir bayt dizisi
olarak gömülür (xxd -i benzeri).  Çıktı: firmware/esp32/src/model_veri.h

Çalıştırma (src klasöründen):  ..\\.venv\\Scripts\\python modeli_c_ye_cevir.py
"""
import json
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
MODEL = KOK / "models" / "kucuk_ag_int8.tflite"
NORM = KOK / "models" / "normalizasyon.json"
CIKTI = KOK / "firmware" / "esp32" / "src" / "model_veri.h"
SINIFLAR = ["Normal", "Ic bilezik", "Bilye", "Dis bilezik"]


def main():
    bayt = MODEL.read_bytes()
    norm = json.loads(NORM.read_text())
    satirlar = []
    for i in range(0, len(bayt), 12):
        satirlar.append("  " + ", ".join(f"0x{b:02x}" for b in bayt[i:i + 12]) + ",")
    dizi = lambda d: ", ".join(f"{v:.9g}f" for v in d)

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    CIKTI.write_text(f"""// OTOMATİK ÜRETİLDİ — elle düzenleme! (src/modeli_c_ye_cevir.py)
// Kaynak: models/{MODEL.name}  ({len(bayt)} bayt)
#pragma once
#include <stdint.h>

// TFLite Micro modelin 16 bayt hizalı olmasını ister
alignas(16) const unsigned char MODEL_VERI[] = {{
{chr(10).join(satirlar)}
}};
const unsigned int MODEL_BOYUT = {len(bayt)};

// Normalizasyon: z = (oznitelik - ORTALAMA) / STD   (Keras Normalization katmanından)
const float NORM_ORTALAMA[{len(norm['ortalama'])}] = {{ {dizi(norm['ortalama'])} }};
const float NORM_STD[{len(norm['std'])}] = {{ {dizi(norm['std'])} }};

const char* const SINIF_ADLARI[{len(SINIFLAR)}] = {{ {", ".join(f'"{s}"' for s in SINIFLAR)} }};
""", encoding="utf-8")
    print(f"Yazıldı: {CIKTI}  ({len(bayt)} bayt model)")


if __name__ == "__main__":
    main()
