// Bilgisayarda C++ öznitelik kodunu test eder.
// Girdi : her satırı 640 sayılık bir pencere olan CSV
// Çıktı : her satırı 22 öznitelik olan CSV
// Derleme: g++ -O2 -I../ortak ozellik_test.cpp -o ozellik_test.exe
#include <cstdio>
#include <cstdlib>
#include "ozellik.h"

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "kullanim: %s girdi.csv cikti.csv\n", argv[0]); return 1; }
    FILE* gir = std::fopen(argv[1], "r");
    FILE* cik = std::fopen(argv[2], "w");
    if (!gir || !cik) { std::fprintf(stderr, "dosya acilamadi\n"); return 1; }

    static float pencere[ozellik::PENCERE_N];
    float oz[ozellik::OZNITELIK_SAYISI];
    int satir = 0;
    while (true) {
        int okunan = 0;
        for (; okunan < ozellik::PENCERE_N; ++okunan)
            if (std::fscanf(gir, " %f%*[,]", &pencere[okunan]) != 1) break;
        if (okunan < ozellik::PENCERE_N) break;
        ozellik::cikar(pencere, oz);
        for (int i = 0; i < ozellik::OZNITELIK_SAYISI; ++i)
            std::fprintf(cik, i ? ",%.8g" : "%.8g", oz[i]);
        std::fprintf(cik, "\n");
        ++satir;
    }
    std::fclose(gir); std::fclose(cik);
    std::printf("%d pencere islendi\n", satir);
    return 0;
}
