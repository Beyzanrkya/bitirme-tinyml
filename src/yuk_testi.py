"""AŞAMA 2b — Daha zor ve dürüst test: farklı yük koşulları

İlk modelde eğitim ve test AYNI kayıttan geliyordu (aynı rulman, aynı yük, aynı gün).
Model "arızayı" değil "o kaydın kendine has izini" öğrenmiş olabilir.

Burada: Model SADECE 0 HP yükteki kayıtlarla eğitilir,
        hiç görmediği 1, 2 ve 3 HP yükteki kayıtlarda test edilir.
(Yük değişince motor devri ve titreşim seviyesi değişir — gerçek hayattaki gibi.)

Çalıştırma:  .venv\\Scripts\\python src\\yuk_testi.py
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from ilk_model import FS_ORJINAL, PENCERE_S, SURE, de_sinyali, hiz_dusur, oznitelik_cikar, pencerele

SINIFLAR = ["Normal", "İç bilezik", "Bilye", "Dış bilezik"]
# yük (HP) -> [Normal, İç bilezik, Bilye, Dış bilezik] dosya numaraları
YUK_DOSYALARI = {
    0: [97, 105, 118, 130],
    1: [98, 106, 119, 131],
    2: [99, 107, 120, 132],
    3: [100, 108, 121, 133],
}


def pencereler_ve_etiketler(yuk: int, fs: int, adim_orani: float):
    n = int(PENCERE_S * fs)
    X, y = [], []
    for etiket, no in enumerate(YUK_DOSYALARI[yuk]):
        x = de_sinyali(no)[: int(SURE * FS_ORJINAL)]
        if fs != FS_ORJINAL:
            x = hiz_dusur(x, fs)
        for p in pencerele(x, n, int(n * adim_orani)):
            X.append(oznitelik_cikar(p)); y.append(etiket)
    return np.array(X), np.array(y)


def senaryo(baslik: str, fs: int):
    print(f"\n=== {baslik} (fs = {fs} Hz) — eğitim: 0 HP ===")
    X_eg, y_eg = pencereler_ve_etiketler(0, fs, 0.5)
    model = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_eg, y_eg)
    for yuk in (1, 2, 3):
        X_te, y_te = pencereler_ve_etiketler(yuk, fs, 1.0)
        tahmin = model.predict(X_te)
        print(f"  Test {yuk} HP: doğruluk %{accuracy_score(y_te, tahmin)*100:5.1f}")
        cm = confusion_matrix(y_te, tahmin, labels=range(4))
        for i, ad in enumerate(SINIFLAR):
            yanlislar = {SINIFLAR[j]: int(cm[i, j]) for j in range(4) if j != i and cm[i, j]}
            if yanlislar:
                print(f"      {ad:<12} -> yanlışlıkla {yanlislar} (toplam {cm[i].sum()})")


if __name__ == "__main__":
    senaryo("A) İdeal sensör", 12_000)
    senaryo("B) ADXL345 gibi", 3_200)
