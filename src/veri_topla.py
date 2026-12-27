"""AŞAMA 5 — Kendi fan düzeneğinden etiketli veri toplama

ESP32'yi 'v' (veri) moduna alır, ADXL345'in ham x,y,z örneklerini (3200 Hz) belirtilen süre
boyunca kaydeder ve data/kendi/ klasörüne CSV olarak yazar. Sonra kartı tespit moduna döndürür.

Kullanım (src klasöründen):
  ..\\.venv\\Scripts\\python veri_topla.py --port COM5 --etiket normal --sure 60
  ..\\.venv\\Scripts\\python veri_topla.py --port COM5 --etiket dengesizlik --sure 60
  ..\\.venv\\Scripts\\python veri_topla.py --port COM5 --etiket gevseklik --sure 60
Kartın COM numarasını görmek için:  ..\\.venv\\Scripts\\pio device list

İPUCU: Her etiket için farklı günlerde/fan hızlarında birkaç kayıt al; eğitim ve testi
FARKLI kayıtlardan yapacağız (Aşama 2'deki "aynı kayıttan test = ezber" dersini hatırla).
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import serial  # pyserial (PlatformIO ile birlikte kuruldu)

KOK = Path(__file__).resolve().parents[1]
HEDEF = KOK / "data" / "kendi"
FS = 3200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="örn. COM5")
    ap.add_argument("--etiket", required=True, help="normal / dengesizlik / gevseklik / rulman ...")
    ap.add_argument("--sure", type=float, default=60, help="kayıt süresi (saniye)")
    a = ap.parse_args()

    HEDEF.mkdir(parents=True, exist_ok=True)
    dosya = HEDEF / f"{a.etiket}_{datetime.now():%Y%m%d_%H%M%S}.csv"

    with serial.Serial(a.port, 921600, timeout=1) as s:
        time.sleep(2)                       # kart USB bağlantısında yeniden başlayabilir
        s.reset_input_buffer()
        s.write(b"v")
        hedef_ornek = int(a.sure * FS)
        sayac, baslangic = 0, time.time()
        with open(dosya, "w") as f:
            f.write("x,y,z\n")
            while sayac < hedef_ornek:
                satir = s.readline().decode(errors="ignore").strip()
                if satir.count(",") != 2 or satir.startswith("MOD"):
                    continue
                f.write(satir + "\n")
                sayac += 1
                if sayac % FS == 0:
                    print(f"\r{sayac // FS} / {int(a.sure)} s", end="", flush=True)
        s.write(b"t")
    gecen = time.time() - baslangic
    print(f"\nKaydedildi: {dosya}\n{sayac} örnek, {gecen:.1f} s -> gerçek hız ≈ {sayac/gecen:.0f} Hz "
          f"(3200'e yakın olmalı; çok düşükse örnek kaçırılıyor demektir)")


if __name__ == "__main__":
    main()
