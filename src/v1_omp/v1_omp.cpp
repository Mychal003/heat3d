// v1 – CPU, wiele wątków (OpenMP)
//
// BAZA:     v0 (src/v0_seq/v0_seq.cpp)
// PROBLEM:  v0 liczy na jednym rdzeniu – procesor ma ich wiele (laptop: 12 rdzeni / 16 wątków),
//           a pozostałe stoją bezczynnie (profil v0: docs/iteracje/v0.md).
// ZMIANA:   jedna dyrektywa OpenMP nad zewnętrzną pętlą (po osi z). Każdy wątek dostaje
//           swój zestaw warstw z i liczy je niezależnie.
// DLACZEGO TO JEST BEZPIECZNE:
//           wątki tylko CZYTAJĄ ze starej tablicy `u`, a każdy punkt nowej tablicy `un`
//           ZAPISUJE dokładnie jeden wątek → brak wyścigów danych (Mattson [3], slajd 12;
//           Hager & Wellein [2], sekcja 6.2). Na końcu pętli jest niejawna bariera
//           ([3], slajd 37), więc następny krok czasu zaczyna się dopiero, gdy wszystkie
//           wątki skończą poprzedni.
// WYNIK:    identyczny bit w bit z v0 (każdy punkt liczony tym samym wzorem, w tej samej kolejności
//           działań – zmienia się tylko to, KTO go liczy). Wydajność: docs/iteracje/v1.md.
//
// Zmiany względem v0 oznaczone są komentarzem [v1].

#include <utility>

#include <omp.h>  // [v1] funkcje OpenMP (omp_get_max_threads, omp_set_num_threads)

#include "driver.hpp"

static void step_v1(const float* u, float* un, int n, float r) {
    const size_t sx = 1;
    const size_t sy = static_cast<size_t>(n);
    const size_t sz = static_cast<size_t>(n) * n;

    // [v1] Podział pętli po z między wątki. schedule(static): każdy wątek dostaje
    //      z góry równy, ciągły kawałek warstw – najmniejszy narzut i dobre wykorzystanie cache.
    //      (Na procesorze z rdzeniami P i E równy podział może być nierówny w czasie –
    //       to sprawdzamy w profilowaniu v1.)
#pragma omp parallel for schedule(static)
    for (int z = 1; z < n - 1; ++z) {
        for (int y = 1; y < n - 1; ++y) {
            for (int x = 1; x < n - 1; ++x) {
                const size_t i = (static_cast<size_t>(z) * n + y) * n + x;
                un[i] = u[i] + r * (u[i - sx] + u[i + sx] +
                                    u[i - sy] + u[i + sy] +
                                    u[i - sz] + u[i + sz] - 6.0f * u[i]);
            }
        }
    }  // [v1] tu niejawna bariera: wszystkie wątki czekają na siebie
}

static SimResult simulate_v1(Grid& u, Grid& tmp, const Params& p) {
    // [v1] --threads T ustawia liczbę wątków; 0 = domyślna (wszystkie procesory logiczne).
    if (p.threads > 0) omp_set_num_threads(p.threads);

    for (int s = 0; s < p.steps; ++s) {
        step_v1(u.ptr(), tmp.ptr(), p.n, p.r);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();  // [v1] raportujemy faktyczną liczbę wątków
    return res;
}

int main(int argc, char** argv) {
    return run_main("v1", argc, argv, simulate_v1);
}
