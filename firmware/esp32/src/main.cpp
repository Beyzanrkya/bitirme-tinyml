// =====================================================================
//  TinyML Kestirimci Bakım — ESP32-S3 + ADXL345
//
//  Çalışma döngüsü (saniyede ~5 kez):
//    1. ADXL345'ten 3200 Hz ile 640 örnek topla (0.2 s)
//    2. 22 öznitelik çıkar (ozellik.h — Python ile birebir aynı)
//    3. Normalize et -> int8'e çevir -> TFLite Micro modelini çalıştır
//    4. Sonucu seri porta yaz:  SONUC,<sınıf>,<olasılıklar>,<süreler>
//
//  Seri porttan komutlar:
//    'v' : VERİ TOPLAMA moduna geç  (ham x,y,z örneklerini akıtır -> src/veri_topla.py)
//    't' : TESPİT moduna dön (varsayılan)
//
//  Kablolama (ADXL345 GY-291 -> ESP32-S3), SPI:
//    VCC -> 3V3     GND -> GND
//    CS  -> GPIO10  SDA (SDI/MOSI) -> GPIO11
//    SDO (MISO) -> GPIO13          SCL (SCLK) -> GPIO12
// =====================================================================
#include <Arduino.h>
#include <SPI.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "ozellik.h"
#include "model_veri.h"

// ------------------------------------------------------------ Ayarlar
constexpr int PIN_CS = 10, PIN_MOSI = 11, PIN_SCK = 12, PIN_MISO = 13;
constexpr int EKSEN = 2;              // 0=x 1=y 2=z : fanın dönme eksenine DİK olan eksen seçilmeli
constexpr float G_BASINA_LSB = 0.0039f;  // tam çözünürlük modunda 3.9 mg/LSB

// ------------------------------------------------------------ ADXL345 (SPI)
namespace adxl {
SPISettings ayar(5000000, MSBFIRST, SPI_MODE3);   // en fazla 5 MHz, mod 3

void yaz(uint8_t reg, uint8_t deger) {
    SPI.beginTransaction(ayar); digitalWrite(PIN_CS, LOW);
    SPI.transfer(reg & 0x3F); SPI.transfer(deger);
    digitalWrite(PIN_CS, HIGH); SPI.endTransaction();
}
void oku(uint8_t reg, uint8_t* tampon, int n) {
    SPI.beginTransaction(ayar); digitalWrite(PIN_CS, LOW);
    SPI.transfer(0x80 | (n > 1 ? 0x40 : 0) | (reg & 0x3F));   // okuma + çoklu bayt
    for (int i = 0; i < n; ++i) tampon[i] = SPI.transfer(0);
    digitalWrite(PIN_CS, HIGH); SPI.endTransaction();
}
bool baslat() {
    pinMode(PIN_CS, OUTPUT); digitalWrite(PIN_CS, HIGH);
    SPI.begin(PIN_SCK, PIN_MISO, PIN_MOSI, PIN_CS);
    uint8_t id; oku(0x00, &id, 1);
    if (id != 0xE5) return false;          // DEVID her zaman 0xE5 olmalı
    yaz(0x2D, 0x00);                        // POWER_CTL: bekleme (ayar yaparken)
    yaz(0x2C, 0x0F);                        // BW_RATE: 3200 Hz
    yaz(0x31, 0x0B);                        // DATA_FORMAT: tam çözünürlük, ±16 g, 4 telli SPI
    yaz(0x38, 0x80);                        // FIFO_CTL: akış (stream) modu, 32 örneklik tampon
    yaz(0x2D, 0x08);                        // POWER_CTL: ölçüme başla
    return true;
}
int fifo_dolu() { uint8_t s; oku(0x39, &s, 1); return s & 0x3F; }
void ornek_oku(float xyz[3]) {
    uint8_t b[6]; oku(0x32, b, 6);
    for (int i = 0; i < 3; ++i) xyz[i] = (int16_t)(b[2*i] | (b[2*i+1] << 8)) * G_BASINA_LSB;
}
}  // namespace adxl

// ------------------------------------------------------------ TFLite Micro
namespace tinyml {
constexpr int ARENA_BOYUT = 8 * 1024;      // ara hesaplar için RAM (model küçük; bol bol yeter)
alignas(16) uint8_t arena[ARENA_BOYUT];
tflite::MicroInterpreter* yorumlayici = nullptr;
TfLiteTensor *giris = nullptr, *cikis = nullptr;

bool baslat() {
    const tflite::Model* model = tflite::GetModel(MODEL_VERI);
    // Modelde kullanılan işlemler: FULLY_CONNECTED, SOFTMAX (+ olası MUL/SUB)
    static tflite::MicroMutableOpResolver<4> islemler;
    islemler.AddFullyConnected(); islemler.AddSoftmax();
    islemler.AddMul(); islemler.AddSub();
    static tflite::MicroInterpreter yr(model, islemler, arena, ARENA_BOYUT);
    yorumlayici = &yr;
    if (yorumlayici->AllocateTensors() != kTfLiteOk) return false;
    giris = yorumlayici->input(0); cikis = yorumlayici->output(0);
    Serial.printf("Model hazir: %u bayt, arena kullanimi %u bayt\n",
                  MODEL_BOYUT, (unsigned)yorumlayici->arena_used_bytes());
    return true;
}

// 22 öznitelik -> sınıf indeksi; olasiliklar[4] doldurulur
int tahmin(const float* oz, float* olasiliklar) {
    const float olcek = giris->params.scale; const int sifir = giris->params.zero_point;
    for (int i = 0; i < ozellik::OZNITELIK_SAYISI; ++i) {
        float z = (oz[i] - NORM_ORTALAMA[i]) / NORM_STD[i];            // normalize
        int q = (int)lroundf(z / olcek) + sifir;                         // int8'e çevir
        giris->data.int8[i] = (int8_t)constrain(q, -128, 127);
    }
    yorumlayici->Invoke();
    int en_iyi = 0;
    for (int k = 0; k < 4; ++k) {
        olasiliklar[k] = (cikis->data.int8[k] - cikis->params.zero_point) * cikis->params.scale;
        if (olasiliklar[k] > olasiliklar[en_iyi]) en_iyi = k;
    }
    return en_iyi;
}
}  // namespace tinyml

// ------------------------------------------------------------ Ana program
static float pencere[ozellik::PENCERE_N];
static float oz[ozellik::OZNITELIK_SAYISI];
static bool veri_modu = false;

void setup() {
    Serial.begin(921600);
    delay(1500);
    Serial.println("\n=== TinyML Kestirimci Bakim ===");
    if (!adxl::baslat()) Serial.println("HATA: ADXL345 bulunamadi (kablolari kontrol et)");
    if (!tinyml::baslat()) Serial.println("HATA: model yuklenemedi");
    ozellik::hazirla();
    Serial.println("Komutlar: v = veri toplama, t = tespit");
}

void loop() {
    if (Serial.available()) {
        char c = Serial.read();
        if (c == 'v') { veri_modu = true;  Serial.println("MOD,VERI"); }
        if (c == 't') { veri_modu = false; Serial.println("MOD,TESPIT"); }
    }

    if (veri_modu) {                       // ham örnekleri bilgisayara akıt
        int n = adxl::fifo_dolu();
        float xyz[3];
        for (int i = 0; i < n; ++i) {
            adxl::ornek_oku(xyz);
            Serial.printf("%.4f,%.4f,%.4f\n", xyz[0], xyz[1], xyz[2]);
        }
        return;
    }

    // 1) 640 örnek topla
    int dolu = 0; float xyz[3];
    uint32_t t0 = micros();
    while (dolu < ozellik::PENCERE_N) {
        int n = adxl::fifo_dolu();
        for (int i = 0; i < n && dolu < ozellik::PENCERE_N; ++i) {
            adxl::ornek_oku(xyz); pencere[dolu++] = xyz[EKSEN];
        }
    }
    uint32_t t1 = micros();
    // 2) Öznitelikler
    ozellik::cikar(pencere, oz);
    uint32_t t2 = micros();
    // 3) Model
    float p[4];
    int sinif = tinyml::tahmin(oz, p);
    uint32_t t3 = micros();
    // 4) Rapor: sınıf, olasılıklar, toplama/öznitelik/model süreleri (ms)
    Serial.printf("SONUC,%s,%.2f,%.2f,%.2f,%.2f,toplama=%.1fms,oznitelik=%.1fms,model=%.2fms\n",
                  SINIF_ADLARI[sinif], p[0], p[1], p[2], p[3],
                  (t1 - t0) / 1000.0f, (t2 - t1) / 1000.0f, (t3 - t2) / 1000.0f);
}
