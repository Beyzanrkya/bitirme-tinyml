"""İlk analiz: CWRU rulman verisini yükle, zaman/frekans grafiklerini çiz,
temel istatistiksel öznitelikleri karşılaştır.

Çalıştırma (proje klasöründen):  .venv\\Scripts\\python src\\ilk_analiz.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import kurtosis, skew

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "data" / "raw" / "cwru"
SONUC = KOK / "results"
FS = 12_000  # Hz, sürücü tarafı (DE) ivmeölçer örnekleme hızı

# dosya numarası -> sınıf adı (0 HP yük, 0.007" arıza çapı)
DOSYALAR = {
    97: "Normal",
    105: "İç bilezik arızası",
    118: "Bilye arızası",
    130: "Dış bilezik arızası",
}


def de_sinyali(no: int) -> np.ndarray:
    """.mat dosyasından sürücü tarafı (DE) titreşim sinyalini al."""
    m = loadmat(VERI / f"{no}.mat")
    anahtar = next(k for k in m if k.endswith("_DE_time"))
    return m[anahtar].ravel()


def oznitelikler(x: np.ndarray) -> dict:
    rms = np.sqrt(np.mean(x**2))
    return {
        "RMS": rms,
        "Tepe": np.max(np.abs(x)),
        "Tepe faktörü": np.max(np.abs(x)) / rms,
        "Basıklık (kurtosis)": kurtosis(x, fisher=False),
        "Çarpıklık (skewness)": skew(x),
    }


def spektrum(x: np.ndarray):
    x = x - x.mean()
    pencere = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * pencere)) * 2 / pencere.sum()
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return f, X


def main():
    SONUC.mkdir(exist_ok=True)
    sinyaller = {ad: de_sinyali(no) for no, ad in DOSYALAR.items()}

    print(f"{'Sınıf':<22}{'Örnek':>9}{'Süre(s)':>9}", end="")
    basliklar = list(oznitelikler(next(iter(sinyaller.values()))).keys())
    for b in basliklar:
        print(f"{b[:12]:>14}", end="")
    print()
    for ad, x in sinyaller.items():
        o = oznitelikler(x)
        print(f"{ad:<22}{len(x):>9}{len(x)/FS:>9.1f}", end="")
        for b in basliklar:
            print(f"{o[b]:>14.3f}", end="")
        print()

    # Zaman ve frekans grafikleri
    fig, eksen = plt.subplots(len(sinyaller), 2, figsize=(13, 2.6 * len(sinyaller)))
    for i, (ad, x) in enumerate(sinyaller.items()):
        n = int(0.1 * FS)  # ilk 0.1 saniye
        t = np.arange(n) / FS * 1000
        eksen[i, 0].plot(t, x[:n], lw=0.7)
        eksen[i, 0].set_title(f"{ad} — zaman (ilk 100 ms)")
        eksen[i, 0].set_ylabel("ivme (g)")
        f, X = spektrum(x[: FS * 2])  # 2 saniyelik parça
        eksen[i, 1].plot(f, X, lw=0.7, color="tab:orange")
        eksen[i, 1].set_xlim(0, 6000)
        eksen[i, 1].set_title(f"{ad} — FFT")
    eksen[-1, 0].set_xlabel("zaman (ms)")
    eksen[-1, 1].set_xlabel("frekans (Hz)")
    fig.tight_layout()
    cikti = SONUC / "01_zaman_ve_fft.png"
    fig.savefig(cikti, dpi=110)
    print(f"\nGrafik kaydedildi: {cikti}")


if __name__ == "__main__":
    main()
