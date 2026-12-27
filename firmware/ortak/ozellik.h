// ozellik.h — Python'daki oznitelik_cikar() fonksiyonunun C++ karşılığı.
//
// Bu dosya hem bilgisayarda (test için) hem ESP32'de AYNEN kullanılır.
// Python ile birebir aynı sayıları üretmesi şarttır; aksi halde model
// eğitimde gördüğünden farklı sayılar alır ve yanlış karar verir.
//
// Girdi : PENCERE_N adet ivme örneği (g cinsinden), 3200 Hz'de 0.2 s = 640 örnek
// Çıktı : OZNITELIK_SAYISI = 22 sayı
//   [0] RMS  [1] Std  [2] Tepe  [3] Tepe faktörü  [4] Basıklık  [5] Çarpıklık
//   [6..21] 16 FFT bandının log10 enerjisi
#pragma once
#include <math.h>

namespace ozellik {

constexpr int PENCERE_N = 640;
constexpr int BANT_SAYISI = 16;
constexpr int OZNITELIK_SAYISI = 6 + BANT_SAYISI;
constexpr int BIN_SAYISI = PENCERE_N / 2 + 1;   // gerçek FFT çıktısı: 321 frekans kutusu

// Hesaplama tabloları (bir kez doldurulur): Hann penceresi + cos/sin tabloları
static float hann[PENCERE_N];
static float cos_t[PENCERE_N];
static float sin_t[PENCERE_N];
static bool hazir = false;

inline void hazirla() {
    const double PI2 = 6.283185307179586;
    for (int n = 0; n < PENCERE_N; ++n) {
        // numpy.hanning(N) = 0.5 - 0.5*cos(2*pi*n/(N-1))
        hann[n] = (float)(0.5 - 0.5 * cos(PI2 * n / (PENCERE_N - 1)));
        cos_t[n] = (float)cos(PI2 * n / PENCERE_N);
        sin_t[n] = (float)sin(PI2 * n / PENCERE_N);
    }
    hazir = true;
}

// x: PENCERE_N örnek (değiştirilmez), cikti: OZNITELIK_SAYISI sayı
inline void cikar(const float* x, float* cikti) {
    if (!hazir) hazirla();

    // 1) Ortalamayı çıkar (Python: p = p - p.mean())
    double toplam = 0;
    for (int n = 0; n < PENCERE_N; ++n) toplam += x[n];
    const double ort = toplam / PENCERE_N;

    static float p[PENCERE_N];
    double m2 = 0, m3 = 0, m4 = 0, tepe = 0;
    for (int n = 0; n < PENCERE_N; ++n) {
        p[n] = (float)(x[n] - ort);
        const double v = p[n], v2 = v * v;
        m2 += v2; m3 += v2 * v; m4 += v2 * v2;
        if (fabs(v) > tepe) tepe = fabs(v);
    }
    m2 /= PENCERE_N; m3 /= PENCERE_N; m4 /= PENCERE_N;

    // 2) İstatistikler (ortalama 0 olduğu için RMS = Std)
    const double rms = sqrt(m2);
    cikti[0] = (float)rms;
    cikti[1] = (float)rms;
    cikti[2] = (float)tepe;
    cikti[3] = (float)(tepe / rms);
    cikti[4] = (float)(m4 / (m2 * m2));        // basıklık (Pearson, fisher=False)
    cikti[5] = (float)(m3 / pow(m2, 1.5));     // çarpıklık

    // 3) Hann pencereli DFT -> güç spektrumu |X[k]|^2, k = 1..320 (k=0 DC atılır)
    //    Doğrudan DFT: 640 x 320 çarpım ~ ESP32-S3'te birkaç milisaniye.
    //    Bölüm: numpy.array_split(320 kutu, 16) -> her bant 20 kutu.
    const int kutu_sayisi = BIN_SAYISI - 1;           // 320
    const int bant_basi = kutu_sayisi / BANT_SAYISI;  // 20 (tam bölünüyor)
    static float pw[PENCERE_N];
    for (int n = 0; n < PENCERE_N; ++n) pw[n] = p[n] * hann[n];

    for (int b = 0; b < BANT_SAYISI; ++b) {
        double enerji = 0;
        for (int k = 1 + b * bant_basi; k < 1 + (b + 1) * bant_basi; ++k) {
            // float toplayıcı: ESP32'nin donanımsal FPU'su sadece float (32 bit) destekler;
            // double yazılımla hesaplanır ve ~10 kat yavaştır.
            float re = 0, im = 0;
            int idx = 0;                                // (k*n) mod N, taşmasız
            for (int n = 0; n < PENCERE_N; ++n) {
                re += pw[n] * cos_t[idx];
                im -= pw[n] * sin_t[idx];
                idx += k; if (idx >= PENCERE_N) idx -= PENCERE_N;
            }
            enerji += re * re + im * im;
        }
        cikti[6 + b] = (float)log10(enerji + 1e-12);
    }
}

}  // namespace ozellik
