"""AŞAMA 4a — C++ öznitelik kodu Python ile aynı sonucu veriyor mu?

1. 1/2/3 HP test pencerelerini (3200 Hz, 640 örnek) CSV'ye yazar
2. firmware/test_pc/ozellik_test.cpp'yi g++ ile derleyip çalıştırır
3. C++ ve Python özniteliklerini sayı sayı karşılaştırır
4. int8 modeli iki öznitelik setiyle de çalıştırıp TAHMİNLERİN aynı olup olmadığına bakar

Çalıştırma (src klasöründen):  ..\\.venv\\Scripts\\python cpp_dogrula.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")
import json
import subprocess
from pathlib import Path

import numpy as np

from ilk_model import FS_ORJINAL, SURE, de_sinyali, hiz_dusur, oznitelik_cikar, pencerele
from kucuk_ag import tflite_tahmin
from yuk_testi import YUK_DOSYALARI

KOK = Path(__file__).resolve().parents[1]
TEST_DIZIN = KOK / "firmware" / "test_pc"
GECICI = KOK / "results" / "cpp_test"
FS, N = 3_200, 640


def main():
    GECICI.mkdir(parents=True, exist_ok=True)

    # 1) Ham pencereler + etiketler
    pencereler, etiketler = [], []
    for yuk in (1, 2, 3):
        for etiket, no in enumerate(YUK_DOSYALARI[yuk]):
            x = hiz_dusur(de_sinyali(no)[: int(SURE * FS_ORJINAL)], FS)
            for p in pencerele(x, N, N):
                pencereler.append(p); etiketler.append(etiket)
    pencereler = np.array(pencereler, dtype=np.float32)
    etiketler = np.array(etiketler)
    np.savetxt(GECICI / "pencereler.csv", pencereler, delimiter=",", fmt="%.9g")

    # 2) Derle + çalıştır
    exe = GECICI / "ozellik_test.exe"
    subprocess.run(["g++", "-O2", "-std=c++17", f"-I{KOK/'firmware'/'ortak'}",
                    str(TEST_DIZIN / "ozellik_test.cpp"), "-o", str(exe)], check=True)
    subprocess.run([str(exe), str(GECICI / "pencereler.csv"), str(GECICI / "cpp_oznitelik.csv")],
                   check=True)
    oz_cpp = np.loadtxt(GECICI / "cpp_oznitelik.csv", delimiter=",")

    # 3) Python öznitelikleri (aynı float32 girdiden)
    oz_py = np.array([oznitelik_cikar(p.astype(np.float64)) for p in pencereler])
    bagil_hata = np.abs(oz_cpp - oz_py) / (np.abs(oz_py) + 1e-9)
    adlar = ["RMS", "Std", "Tepe", "Tepe faktörü", "Basıklık", "Çarpıklık"] + \
            [f"FFT bandı {i+1}" for i in range(16)]
    print(f"\n{len(pencereler)} pencere karşılaştırıldı.")
    print(f"{'Öznitelik':<16}{'En büyük bağıl fark':>22}")
    for i, ad in enumerate(adlar):
        print(f"{ad:<16}{bagil_hata[:, i].max():>21.2e}")
    print(f"TÜMÜ: en büyük bağıl fark = {bagil_hata.max():.2e}")

    # 4) Model tahminleri aynı mı?
    model_bayt = (KOK / "models" / "kucuk_ag_int8.tflite").read_bytes()
    norm = json.loads((KOK / "models" / "normalizasyon.json").read_text())
    ortalama, std = np.array(norm["ortalama"]), np.array(norm["std"])
    t_py = tflite_tahmin(model_bayt, (oz_py - ortalama) / std)
    t_cpp = tflite_tahmin(model_bayt, (oz_cpp - ortalama) / std)
    print(f"\nint8 model: Python öznitelikleriyle doğruluk %{np.mean(t_py == etiketler)*100:.1f}, "
          f"C++ öznitelikleriyle %{np.mean(t_cpp == etiketler)*100:.1f}")
    print(f"İki yolun tahmini {np.sum(t_py != t_cpp)} / {len(t_py)} pencerede farklı.")


if __name__ == "__main__":
    main()
