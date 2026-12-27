"""AŞAMA 2 — İlk makine öğrenmesi modeli (Random Forest)

Bu betik iki senaryoyu karşılaştırır:
  A) "İdeal sensör"  : CWRU'nun orijinal 12.000 Hz verisi
  B) "ADXL345 gibi"  : Aynı veri, ADXL345'in en yüksek hızı olan 3.200 Hz'e indirilmiş

Adımlar:
  1. Sinyali yükle (ve B için örnekleme hızını düşür)
  2. Sinyali ZAMANA GÖRE eğitim (%70) / test (%30) olarak böl
  3. Her parçayı kısa pencerelere (0.2 s) ayır
  4. Her pencereden öznitelik çıkar (istatistik + FFT bant enerjileri)
  5. Random Forest eğit, test verisinde doğruluğu ölç

Çalıştırma (proje klasöründen):  .venv\\Scripts\\python src\\ilk_model.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "data" / "raw" / "cwru"
SONUC = KOK / "results"

FS_ORJINAL = 12_000          # CWRU örnekleme hızı (Hz)
SURE = 10.0                  # her sınıftan kaç saniye kullanılacak (sınıflar dengeli olsun diye)
PENCERE_S = 0.2              # pencere uzunluğu (saniye)
EGITIM_ORANI = 0.7           # sinyalin ilk %70'i eğitim, son %30'u test
BANT_SAYISI = 16             # FFT spektrumunu kaç banda böleceğiz

DOSYALAR = {
    97: "Normal",
    105: "İç bilezik",
    118: "Bilye",
    130: "Dış bilezik",
}


# ---------------------------------------------------------------- 1. Yükleme
def de_sinyali(no: int) -> np.ndarray:
    m = loadmat(VERI / f"{no}.mat")
    anahtar = next(k for k in m if k.endswith("_DE_time"))
    return m[anahtar].ravel()


def hiz_dusur(x: np.ndarray, fs_yeni: int) -> np.ndarray:
    """12.000 Hz -> fs_yeni Hz. resample_poly önce alçak geçiren filtre uygular,
    yani fs_yeni/2'nin üstündeki frekansları siler (gerçek sensör de bunu görmez)."""
    from math import gcd
    g = gcd(fs_yeni, FS_ORJINAL)
    return resample_poly(x, fs_yeni // g, FS_ORJINAL // g)


# ---------------------------------------------------------------- 3. Pencereleme
def pencerele(x: np.ndarray, n: int, adim: int) -> np.ndarray:
    """x'i n uzunluklu pencerelere böl; her pencere bir öncekinden `adim` kadar ileride."""
    baslangiclar = range(0, len(x) - n + 1, adim)
    return np.stack([x[b : b + n] for b in baslangiclar])


# ---------------------------------------------------------------- 4. Öznitelikler
def oznitelik_adlari(fs: int) -> list[str]:
    istatistik = ["RMS", "Std", "Tepe", "Tepe faktörü", "Basıklık", "Çarpıklık"]
    bant_genisligi = (fs / 2) / BANT_SAYISI
    bantlar = [f"FFT {int(i*bant_genisligi)}-{int((i+1)*bant_genisligi)} Hz"
               for i in range(BANT_SAYISI)]
    return istatistik + bantlar


def oznitelik_cikar(p: np.ndarray) -> np.ndarray:
    p = p - p.mean()
    rms = np.sqrt(np.mean(p**2))
    tepe = np.max(np.abs(p))
    istatistik = [rms, p.std(), tepe, tepe / rms,
                  kurtosis(p, fisher=False), skew(p)]

    # FFT -> genlik spektrumu -> eşit genişlikte bantlara böl -> her bandın log-enerjisi
    spektrum = np.abs(np.fft.rfft(p * np.hanning(len(p)))) ** 2
    bantlar = np.array_split(spektrum[1:], BANT_SAYISI)   # [1:] = DC bileşenini at
    bant_enerji = [np.log10(b.sum() + 1e-12) for b in bantlar]
    return np.array(istatistik + bant_enerji)


# ---------------------------------------------------------------- 2+3+4 birlikte
def veri_seti_olustur(fs: int):
    n = int(PENCERE_S * fs)
    X_eg, y_eg, X_te, y_te = [], [], [], []
    for etiket, (no, ad) in enumerate(DOSYALAR.items()):
        x = de_sinyali(no)[: int(SURE * FS_ORJINAL)]
        if fs != FS_ORJINAL:
            x = hiz_dusur(x, fs)

        # 2. ZAMANA GÖRE bölme: önce böl, SONRA pencerele -> eğitim/test asla örtüşmez
        sinir = int(len(x) * EGITIM_ORANI)
        egitim, test = x[:sinir], x[sinir:]

        # Eğitimde %50 örtüşen pencereler (daha çok örnek), testte örtüşmesiz
        for p in pencerele(egitim, n, n // 2):
            X_eg.append(oznitelik_cikar(p)); y_eg.append(etiket)
        for p in pencerele(test, n, n):
            X_te.append(oznitelik_cikar(p)); y_te.append(etiket)
    return np.array(X_eg), np.array(y_eg), np.array(X_te), np.array(y_te)


# ---------------------------------------------------------------- 5. Eğitim + değerlendirme
def senaryo(baslik: str, fs: int, eksen):
    X_eg, y_eg, X_te, y_te = veri_seti_olustur(fs)
    model = RandomForestClassifier(n_estimators=200, random_state=0)
    model.fit(X_eg, y_eg)
    tahmin = model.predict(X_te)
    dogruluk = accuracy_score(y_te, tahmin)

    print(f"\n=== {baslik} (fs = {fs} Hz, görülebilen en yüksek frekans = {fs//2} Hz) ===")
    print(f"Eğitim penceresi: {len(y_eg)}   Test penceresi: {len(y_te)}   "
          f"Öznitelik sayısı: {X_eg.shape[1]}")
    print(f"Test doğruluğu: %{dogruluk*100:.1f}")

    adlar = oznitelik_adlari(fs)
    sira = np.argsort(model.feature_importances_)[::-1][:5]
    print("En önemli 5 öznitelik:")
    for i in sira:
        print(f"   {adlar[i]:<22} {model.feature_importances_[i]:.3f}")

    cm = confusion_matrix(y_te, tahmin)
    ConfusionMatrixDisplay(cm, display_labels=list(DOSYALAR.values())).plot(
        ax=eksen, colorbar=False, cmap="Blues")
    eksen.set_title(f"{baslik}\nDoğruluk: %{dogruluk*100:.1f}")
    eksen.set_xlabel("Modelin tahmini"); eksen.set_ylabel("Gerçek sınıf")
    return dogruluk


def main():
    SONUC.mkdir(exist_ok=True)
    fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))
    senaryo("A) İdeal sensör", 12_000, eksenler[0])
    senaryo("B) ADXL345 gibi", 3_200, eksenler[1])
    fig.tight_layout()
    cikti = SONUC / "02_karisiklik_matrisi.png"
    fig.savefig(cikti, dpi=110)
    print(f"\nGrafik kaydedildi: {cikti}")


if __name__ == "__main__":
    main()
