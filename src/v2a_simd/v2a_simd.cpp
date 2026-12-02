// v2a – CPU, OpenMP + wektoryzacja (SIMD)
//
// BAZA:     v1b (src/v1b_omp_locals/v1b_omp_locals.cpp)
// PROBLEM:  raport kompilatora (/Qvec-report:2) dla najgłębszej pętli v0, v1 i v1b: kod 1200
//           „pętla zawiera zależności danych między iteracjami”. Kompilator nie wie, czy tablice
//           u (odczyt) i un (zapis) nie nachodzą na siebie w pamięci, więc liczy punkt po punkcie.
//           Pomiary v1b (docs/iteracje/v1b.md): przy 4 wątkach ~92% ideału dla kodu skalarnego –
//           ograniczeniem jest sama szybkość obliczeń, nie pamięć.
// ZMIANA:   1. wskaźniki na 7 potrzebnych „wierszy” siatki (środkowy, y±1, z±1) i do wiersza wyniku,
//              oznaczone __restrict – obietnica dla kompilatora, że zapis do `o` nie zmienia danych
//              czytanych przez pozostałe wskaźniki (u i un to dwie osobne tablice, więc to prawda),
//           2. najgłębsza pętla ma prosty indeks x (bez liczenia i = (z*n+y)*n+x w każdym kroku),
//           3. dyrektywa „ivdep” (ignore vector dependencies) – to samo zapewnienie podane wprost.
//           Dzięki temu kompilator może liczyć kilka punktów naraz jedną instrukcją wektorową:
//           4 floaty (SSE2, domyślnie w MSVC) albo 8 floatów (AVX2, wariant heat_v2a_avx2).
// DLACZEGO WYNIK SIĘ NIE ZMIENIA:
//           każdy punkt jest liczony tym samym wzorem i w tej samej kolejności działań – wektor
//           liczy po prostu kilka NIEZALEŻNYCH punktów jednocześnie.
// WYNIK:    docs/iteracje/v2a.md
//
// Zmiany względem v1b oznaczone są komentarzem [v2a].

#include <cstddef>
#include <utility>

#include <omp.h>

#include "driver.hpp"

static void step_v2a(const float* u, float* un, int n, float r) {
#pragma omp parallel
    {
        const int nn = n;
        const float rr = r;
        const std::ptrdiff_t sy = nn;                                   // [v2a] ptrdiff_t: przesunięcia mogą być ujemne
        const std::ptrdiff_t sz = static_cast<std::ptrdiff_t>(nn) * nn;
        const int last = nn - 1;

#pragma omp for schedule(static)
        for (int z = 1; z < last; ++z) {
            for (int y = 1; y < last; ++y) {
                const std::ptrdiff_t base = (static_cast<std::ptrdiff_t>(z) * nn + y) * nn;
                // [v2a] wskaźniki na początki potrzebnych wierszy; __restrict = „nie nachodzą na siebie”
                const float* __restrict c  = u + base;       // wiersz (y,   z)
                const float* __restrict ym = c - sy;         // wiersz (y-1, z)
                const float* __restrict yp = c + sy;         // wiersz (y+1, z)
                const float* __restrict zm = c - sz;         // wiersz (y,   z-1)
                const float* __restrict zp = c + sz;         // wiersz (y,   z+1)
                float* __restrict o = un + base;             // wiersz wyniku

                // [v2a] „ivdep”: kolejne iteracje x są od siebie niezależne – można je wektoryzować
#if defined(_MSC_VER)
#pragma loop(ivdep)
#elif defined(__GNUC__)
#pragma GCC ivdep
#endif
                for (int x = 1; x < last; ++x) {
                    o[x] = c[x] + rr * (c[x - 1] + c[x + 1] +
                                        ym[x] + yp[x] +
                                        zm[x] + zp[x] - 6.0f * c[x]);
                }
            }
        }
    }
}

static SimResult simulate_v2a(Grid& u, Grid& tmp, const Params& p) {
    if (p.threads > 0) omp_set_num_threads(p.threads);
    for (int s = 0; s < p.steps; ++s) {
        step_v2a(u.ptr(), tmp.ptr(), p.n, p.r);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();
    return res;
}

int main(int argc, char** argv) {
#ifdef HEAT_AVX2
    return run_main("v2a_avx2", argc, argv, simulate_v2a);
#else
    return run_main("v2a", argc, argv, simulate_v2a);
#endif
}
