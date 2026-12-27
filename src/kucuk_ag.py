"""AŞAMA 3 — ESP32'ye sığacak küçük sinir ağı + int8 nicemleme

Hedef donanım ADXL345 olduğu için veri 3.200 Hz'e indirilmiş halde kullanılır (senaryo B).
Eğitim: 0 HP   |   Test: hiç görülmemiş 1, 2, 3 HP  (yuk_testi.py ile aynı düzen)

Adımlar:
  1. Öznitelikleri hazırla (22 sayı / pencere)  -> yuk_testi.py'deki fonksiyonlar
  2. Küçük sinir ağı kur:  22 giriş -> 16 nöron -> 8 nöron -> 4 çıkış (sınıf olasılıkları)
  3. Eğit (doğrulama verisiyle erken durdurma)
  4. TFLite'a çevir: (a) float32  (b) int8 nicemlenmiş
  5. Üç modeli (Keras, TFLite float, TFLite int8) aynı test verisinde karşılaştır

Çalıştırma (src klasöründen):  ..\\.venv\\Scripts\\python kucuk_ag.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"        # TensorFlow'un uzun log mesajlarını gizle
import warnings
warnings.filterwarnings("ignore")               # zararsız "deprecated" uyarılarını gizle
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from yuk_testi import pencereler_ve_etiketler

KOK = Path(__file__).resolve().parents[1]
MODELLER = KOK / "models"
FS = 3_200                       # ADXL345 senaryosu
SINIF_SAYISI = 4
tf.keras.utils.set_random_seed(0)  # her çalıştırmada aynı sonuç çıksın (tekrarlanabilirlik)


def tflite_tahmin(model_bayt: bytes, X: np.ndarray) -> np.ndarray:
    """Bir .tflite modelini bilgisayarda, ESP32'deki gibi çalıştırıp sınıf tahminlerini döndür."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        Interpreter = tf.lite.Interpreter
    yorumlayici = Interpreter(model_content=model_bayt)
    yorumlayici.allocate_tensors()
    giris = yorumlayici.get_input_details()[0]
    cikis = yorumlayici.get_output_details()[0]

    tahminler = []
    for ornek in X.astype(np.float32):
        if giris["dtype"] == np.int8:
            # int8 modelde giriş de int8: gerçek sayı -> tam sayı  (q = x / ölçek + sıfır_noktası)
            olcek, sifir = giris["quantization"]
            ornek = np.clip(np.round(ornek / olcek + sifir), -128, 127).astype(np.int8)
        yorumlayici.set_tensor(giris["index"], ornek[None, :])
        yorumlayici.invoke()
        tahminler.append(np.argmax(yorumlayici.get_tensor(cikis["index"])[0]))
    return np.array(tahminler)


def main():
    MODELLER.mkdir(exist_ok=True)

    # ------------------------------------------------ 1. Veri
    X_eg, y_eg = pencereler_ve_etiketler(0, FS, 0.5)
    testler = {yuk: pencereler_ve_etiketler(yuk, FS, 1.0) for yuk in (1, 2, 3)}

    # Eğitim verisinin %20'sini "doğrulama" olarak ayır (karıştırarak, her sınıftan eşit)
    rng = np.random.default_rng(0)
    sira = rng.permutation(len(y_eg))
    ayrim = int(0.8 * len(sira))
    X_tr, y_tr = X_eg[sira[:ayrim]], y_eg[sira[:ayrim]]
    X_dog, y_dog = X_eg[sira[ayrim:]], y_eg[sira[ayrim:]]
    print(f"Eğitim: {len(y_tr)}  Doğrulama: {len(y_dog)}  "
          f"Test: {sum(len(t[1]) for t in testler.values())} pencere")

    # ------------------------------------------------ 2. Model
    # Normalization katmanı: her özniteliği ortalaması 0, std'si 1 olacak şekilde ölçekler.
    # (RMS ~0.1 iken FFT log-enerjisi ~ -3...+3; ölçeklemezsek ağ büyük sayılara takılır.)
    normallestir = tf.keras.layers.Normalization()
    normallestir.adapt(X_tr)

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(X_tr.shape[1],)),
        normallestir,
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(SINIF_SAYISI, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    # ------------------------------------------------ 3. Eğitim
    erken_dur = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=20, restore_best_weights=True)
    gecmis = model.fit(X_tr, y_tr, validation_data=(X_dog, y_dog),
                       epochs=300, batch_size=16, callbacks=[erken_dur], verbose=0)
    print(f"Eğitim {len(gecmis.history['loss'])} turda (epoch) durdu. "
          f"Doğrulama doğruluğu: %{max(gecmis.history['val_accuracy'])*100:.1f}")

    # ------------------------------------------------ 4. TFLite dönüşümü
    # (a) float32: model aynen, sadece TFLite biçiminde
    float_bayt = tf.lite.TFLiteConverter.from_keras_model(model).convert()

    # (b) int8: ağırlıklar VE ara hesaplar 8-bit tam sayıya çevrilir.
    #
    # ÖNEMLİ (Aşama 4'te eklendi): Normalleştirmeyi int8 modelin DIŞINA alıyoruz.
    # Model içinde kalırsa 22 ham öznitelik TEK bir int8 ölçeğini paylaşır; RMS (~0.07)
    # gibi küçük sayılar sadece birkaç basamakla temsil edilir. Dışarıda olunca ESP32
    # z = (x - ortalama) / std hesabını float yapar, model zaten ölçekli sayılar alır.
    ortalama = normallestir.mean.numpy().ravel()
    std = np.sqrt(normallestir.variance.numpy().ravel())
    normalize = lambda X: ((X - ortalama) / std).astype(np.float32)
    (MODELLER / "normalizasyon.json").write_text(json.dumps(
        {"ortalama": ortalama.tolist(), "std": std.tolist()}, indent=1))

    cekirdek = tf.keras.Sequential([tf.keras.Input(shape=(X_tr.shape[1],))] + model.layers[1:])

    # "Temsilci veri" (representative dataset): dönüştürücü gerçek örneklere bakıp
    # her katmandaki sayıların aralığını öğrenir, ölçeği buna göre seçer.
    def temsilci_veri():
        for ornek in normalize(X_tr[:200]):
            yield [ornek[None, :]]

    donusturucu = tf.lite.TFLiteConverter.from_keras_model(cekirdek)
    donusturucu.optimizations = [tf.lite.Optimize.DEFAULT]
    donusturucu.representative_dataset = temsilci_veri
    donusturucu.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    donusturucu.inference_input_type = tf.int8
    donusturucu.inference_output_type = tf.int8
    int8_bayt = donusturucu.convert()

    (MODELLER / "kucuk_ag_float32.tflite").write_bytes(float_bayt)
    (MODELLER / "kucuk_ag_int8.tflite").write_bytes(int8_bayt)

    # ------------------------------------------------ 5. Karşılaştırma
    print("\n" + "=" * 62)
    print(f"{'Model':<20}{'Boyut':>10}{'1 HP':>10}{'2 HP':>10}{'3 HP':>10}")
    print("-" * 62)
    satirlar = [
        ("Keras (float32)", None, lambda X: np.argmax(model.predict(X, verbose=0), axis=1)),
        ("TFLite float32", len(float_bayt), lambda X: tflite_tahmin(float_bayt, X)),
        ("TFLite int8", len(int8_bayt), lambda X: tflite_tahmin(int8_bayt, normalize(X))),
    ]
    for ad, boyut, tahmin_et in satirlar:
        boyut_yazi = f"{boyut/1024:.1f} KB" if boyut else "-"
        print(f"{ad:<20}{boyut_yazi:>10}", end="")
        for yuk, (X_te, y_te) in testler.items():
            print(f"{np.mean(tahmin_et(X_te) == y_te)*100:>9.1f}%", end="")
        print()
    print("=" * 62)
    print(f"Modeller kaydedildi: {MODELLER}")


if __name__ == "__main__":
    main()
