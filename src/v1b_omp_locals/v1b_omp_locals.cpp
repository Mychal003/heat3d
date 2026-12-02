// v1b – CPU, OpenMP: usunięcie narzutu wygenerowanego kodu (lokalne kopie parametrów)
//
// BAZA:     v1 (src/v1_omp/v1_omp.cpp)
// PROBLEM:  v1 na 1 wątku jest ~1,8× wolniejsze od v0 (P: 456 vs 802 MLUPS, E: 260 vs 413 MLUPS),
//           choć algorytm jest ten sam (docs/iteracje/v1.md).
//           Raport kompilatora MSVC (/Qvec-report:2) dla pętli po y i x w v1 podaje kod 501:
//           „zmienna indukcyjna nie jest lokalna albo górna granica pętli nie jest niezmiennicza”.
//           Przyczyna: MSVC przenosi ciało `#pragma omp parallel for` do osobnej funkcji, a zmienne
//           n, r, sy, sz, u, un dostaje przez wskaźnik do wspólnej struktury. Ponieważ pętla
//           zapisuje do pamięci (un[i] = ...), kompilator nie może wykluczyć, że zapis zmienia
//           te zmienne – więc w każdej iteracji czyta je ponownie z pamięci i nie może upraszczać
//           pętli. W v0 ten problem nie występuje (tam to zwykłe zmienne lokalne funkcji).
// ZMIANA:   osobno `#pragma omp parallel` i `#pragma omp for`; między nimi każdy wątek robi
//           LOKALNE kopie wszystkich parametrów pętli. Lokalnych zmiennych żaden zapis do tablicy
//           nie może zmienić, więc kompilator trzyma je w rejestrach.
//           Celowo NIE zmieniamy niczego innego (bez __restrict, bez wektoryzacji) – żeby zmierzyć
//           wpływ tylko tej jednej poprawki.
// OCZEKIWANIA: v1b na 1 wątku ≈ v0; skalowanie jak w v1, ale z wyższego poziomu.
// WYNIK:    identyczny bit w bit z v0. Wydajność: docs/iteracje/v1b.md.
//
// Zmiany względem v1 oznaczone są komentarzem [v1b].

#include <utility>

#include <omp.h>

#include "driver.hpp"

static void step_v1b(const float* u, float* un, int n, float r) {
    // [v1b] Region równoległy osobno, żeby wewnątrz móc zrobić lokalne kopie parametrów.
#pragma omp parallel
    {
        // [v1b] Lokalne (prywatne dla wątku) kopie – kompilator wie, że nic ich nie zmieni.
        const int nn = n;
        const float rr = r;
        const float* const a = u;
        float* const b = un;
        const size_t sy = static_cast<size_t>(nn);
        const size_t sz = static_cast<size_t>(nn) * nn;
        const int last = nn - 1;

        // [v1b] Podział pracy taki sam jak w v1 (schedule(static) po osi z).
#pragma omp for schedule(static)
        for (int z = 1; z < last; ++z) {
            for (int y = 1; y < last; ++y) {
                for (int x = 1; x < last; ++x) {
                    const size_t i = (static_cast<size_t>(z) * nn + y) * nn + x;
                    b[i] = a[i] + rr * (a[i - 1] + a[i + 1] +
                                        a[i - sy] + a[i + sy] +
                                        a[i - sz] + a[i + sz] - 6.0f * a[i]);
                }
            }
        }  // niejawna bariera na końcu `omp for`
    }
}

static SimResult simulate_v1b(Grid& u, Grid& tmp, const Params& p) {
    if (p.threads > 0) omp_set_num_threads(p.threads);
    for (int s = 0; s < p.steps; ++s) {
        step_v1b(u.ptr(), tmp.ptr(), p.n, p.r);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();
    return res;
}

int main(int argc, char** argv) {
    return run_main("v1b", argc, argv, simulate_v1b);
}
