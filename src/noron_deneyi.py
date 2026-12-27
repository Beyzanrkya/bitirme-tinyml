"""AŞAMA 3b — Nöron sayısı deneyi

Soru: İlk gizli katmandaki nöron sayısı (4 / 16 / 64) modelin boyutunu ve
      hiç görmediği 3 HP yükteki doğruluğu nasıl etkiler?

Tek denemeye güvenmemek için her ayar 3 farklı rastgele başlangıçla (tohum/seed) eğitilir;
ortalama ve en düşük-en yüksek değerler raporlanır.

Çalıştırma (src klasöründen):  ..\\.venv\\Scripts\\python noron_deneyi.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore")
import contextlib
import io

import numpy as np
import tensorflow as tf

from kucuk_ag import FS, SINIF_SAYISI, tflite_tahmin
from yuk_testi import pencereler_ve_etiketler

NORON_SAYILARI = [4, 16, 64]
TOHUMLAR = [0, 1, 2]


def egit_ve_olc(X_tr, y_tr, X_dog, y_dog, testler, gizli: int, tohum: int) -> dict:
    tf.keras.utils.set_random_seed(tohum)
    normallestir = tf.keras.layers.Normalization()
    normallestir.adapt(X_tr)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(X_tr.shape[1],)),
        normallestir,
        tf.keras.layers.Dense(gizli, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(SINIF_SAYISI, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_tr, y_tr, validation_data=(X_dog, y_dog), epochs=300, batch_size=16, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=20, restore_best_weights=True)])

    def temsilci_veri():
        for ornek in X_tr[:200]:
            yield [ornek[None, :].astype(np.float32)]

    d = tf.lite.TFLiteConverter.from_keras_model(model)
    d.optimizations = [tf.lite.Optimize.DEFAULT]
    d.representative_dataset = temsilci_veri
    d.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    d.inference_input_type = tf.int8
    d.inference_output_type = tf.int8
    with contextlib.redirect_stdout(io.StringIO()):   # dönüştürücünün kalabalık çıktısını gizle
        int8_bayt = d.convert()

    sonuc = {
        "param": model.count_params() - normallestir.count_params(),
        "boyut": len(int8_bayt),
        "egitim": np.mean(np.argmax(model.predict(X_tr, verbose=0), 1) == y_tr),
    }
    for yuk, (X_te, y_te) in testler.items():
        sonuc[yuk] = np.mean(tflite_tahmin(int8_bayt, X_te) == y_te)
    return sonuc


def main():
    X_eg, y_eg = pencereler_ve_etiketler(0, FS, 0.5)
    testler = {yuk: pencereler_ve_etiketler(yuk, FS, 1.0) for yuk in (1, 2, 3)}
    sira = np.random.default_rng(0).permutation(len(y_eg))
    ayrim = int(0.8 * len(sira))
    X_tr, y_tr = X_eg[sira[:ayrim]], y_eg[sira[:ayrim]]
    X_dog, y_dog = X_eg[sira[ayrim:]], y_eg[sira[ayrim:]]

    print(f"{'Nöron':>6}{'Param':>8}{'int8':>9}{'Eğitim':>9}{'1 HP':>8}{'2 HP':>8}"
          f"{'3 HP ort.':>11}{'3 HP (min–max)':>17}")
    print("-" * 76)
    for gizli in NORON_SAYILARI:
        sonuclar = [egit_ve_olc(X_tr, y_tr, X_dog, y_dog, testler, gizli, t) for t in TOHUMLAR]
        ort = lambda k: np.mean([s[k] for s in sonuclar]) * 100
        uc3 = [s[3] * 100 for s in sonuclar]
        print(f"{gizli:>6}{sonuclar[0]['param']:>8}{sonuclar[0]['boyut']/1024:>7.1f}KB"
              f"{ort('egitim'):>8.1f}%{ort(1):>7.1f}%{ort(2):>7.1f}%{ort(3):>10.1f}%"
              f"{f'{min(uc3):.1f}–{max(uc3):.1f}%':>17}")
        print(f"{'':>6}3 HP her tohum: " + ", ".join(f"%{u:.1f}" for u in uc3))


if __name__ == "__main__":
    main()
