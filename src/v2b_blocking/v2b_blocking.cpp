// v2b – CPU, OpenMP + wektoryzacja (AVX2) + blokowanie pod cache w osi y
//
// BAZA:     v2a w wariancie AVX2 (src/v2a_simd/v2a_simd.cpp, heat_v2a_avx2)
// PROBLEM:  dla siatki 512³ v2a na 12 wątkach (3119 MLUPS) jest wolniejsze niż na 4 wątkach
//           (3831 MLUPS) i tak samo szybkie jak v1b bez wektoryzacji (3092 MLUPS) –
//           docs/iteracje/v2a.md. Każdy wątek przechodzi swój kawałek siatki całymi warstwami z,
//           a do policzenia warstwy z potrzebuje też warstw z−1 i z+1. Jedna warstwa 512³ to 1 MB,
//           więc „okno” jednego wątku to ~3 MB, a 12 wątków to ~36 MB > 18 MB L3.
//           Warstwy wypadają z cache, zanim zostaną użyte ponownie, i są czytane z RAM kilka razy.
// ZMIANA:   siatkę dzielimy na pasy o wysokości B wierszy w osi y („bloki”). Dla każdego pasa
//           wątki przechodzą swoje warstwy z, ale tylko w obrębie tego pasa. Okno jednego wątku
//           to wtedy 3 × B × n × 4 B, np. dla B = 16 i n = 512: 3 × 16 × 512 × 4 B = 96 KB –
//           mieści się w L2 każdego rdzenia, więc warstwy z−1, z, z+1 są używane ponownie z cache
//           i każdy punkt trafia z RAM tylko raz na krok (Hager & Wellein [2], blokowanie
//           pętli dla algorytmu Jacobiego).
//           Koszt: po każdym pasie jest bariera (wątki czekają na siebie) – n/B barier na krok.
//           Wysokość bloku: parametr --block. Domyślnie 64 – dobrane pomiarem (przegląd B = 4..64,
//           docs/iteracje/v2b.md, sekcja 4.1); na innym procesorze sprawdzić ponownie.
// DLACZEGO WYNIK SIĘ NIE ZMIENIA:
//           zmienia się tylko kolejność, w jakiej liczymy punkty. Każdy punkt nowej tablicy zależy
//           wyłącznie od starej tablicy, więc kolejność nie ma wpływu na wynik.
// WYNIK:    docs/iteracje/v2b.md
//
// Zmiany względem v2a oznaczone są komentarzem [v2b].

#include <algorithm>
#include <cstddef>
#include <utility>

#include <omp.h>

#include "driver.hpp"

static void step_v2b(const float* u, float* un, int n, float r, int block) {
#pragma omp parallel
    {
        const int nn = n;
        const float rr = r;
        const std::ptrdiff_t sy = nn;
        const std::ptrdiff_t sz = static_cast<std::ptrdiff_t>(nn) * nn;
        const int last = nn - 1;
        const int by = block;

        // [v2b] Pętla po pasach w osi y – wykonują ją WSZYSTKIE wątki, ten sam pas naraz.
        for (int y0 = 1; y0 < last; y0 += by) {
            const int y1 = std::min(y0 + by, last);

            // [v2b] W obrębie pasa: podział warstw z między wątki, jak w v2a.
            //       Na końcu `omp for` jest bariera – następny pas zaczyna się, gdy wszyscy skończą.
#pragma omp for schedule(static)
            for (int z = 1; z < last; ++z) {
                for (int y = y0; y < y1; ++y) {   // [v2b] tylko wiersze z bieżącego pasa
                    const std::ptrdiff_t base = (static_cast<std::ptrdiff_t>(z) * nn + y) * nn;
                    const float* __restrict c  = u + base;
                    const float* __restrict ym = c - sy;
                    const float* __restrict yp = c + sy;
                    const float* __restrict zm = c - sz;
                    const float* __restrict zp = c + sz;
                    float* __restrict o = un + base;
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
}

static SimResult simulate_v2b(Grid& u, Grid& tmp, const Params& p) {
    if (p.threads > 0) omp_set_num_threads(p.threads);
    const int block = p.block > 0 ? p.block : 64;  // [v2b] domyślna wysokość bloku (dobrana pomiarem)
    for (int s = 0; s < p.steps; ++s) {
        step_v2b(u.ptr(), tmp.ptr(), p.n, p.r, block);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();
    return res;
}

int main(int argc, char** argv) {
    return run_main("v2b", argc, argv, simulate_v2b);
}
