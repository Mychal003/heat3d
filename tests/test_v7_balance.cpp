// Test v7 (automatyczny dobór podziału) BEZ KARTY GRAFICZNEJ (docs/iteracje/v7.md, sekcja 2).
//
// Część A – MECHANIZM: run_balanced_v7 z balance_v7.hpp (ten sam kod co w heat_v7) z emulatorem strumieni CUDA
//   (emu_streams.hpp). Polityka jest LOSOWA: po każdym segmencie wybiera dowolny podział, więc warstwy są
//   przenoszone w obie strony, po jednej i prawie wszystkie naraz; segmenty losowej długości (od 1 kroku).
//   Wynik porównywany bit w bit z krokiem wzorcowym. Dodatkowo emulator zgłasza oczekiwanie na zdarzenie
//   niezapisane w bieżącym segmencie i przenoszenie warstw bez pełnej synchronizacji.
// Część B – POLITYKA: BalancerV7 na syntetycznych czasach (model z pomiarów v6 na MICHAL_PC i warianty),
//   z szumem pomiaru. Sprawdzamy, że z dowolnego punktu startowego dochodzi do podziału z zapasem
//   i potem się nie waha.
//
// Użycie: test_v7_balance [liczba_losowan=3] [max_opoznienie_us=200]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "balance_v7.hpp"
#include "emu_streams.hpp"

// ---------------------------------------------------------------------------------------------- część A
static int test_mechanism(int seeds, int max_us) {
    std::mt19937 drng(5);
    std::uniform_real_distribution<float> D(0.f, 1.f);
    int total = 0, fails = 0, badw = 0, unsynced = 0, migrations = 0;
    for (int n : {4, 5, 8, 12, 25})
        for (int steps : {1, 2, 5, 13, 30})
            for (int seed = 0; seed < seeds; ++seed) {
                std::mt19937 prng(977u * seed + 31u * steps + n);
                BalanceParamsV7 bp;
                bp.seg_min = 1 + static_cast<int>(prng() % 3);
                bp.seg_max = bp.seg_min + static_cast<int>(prng() % 6);
                auto random_policy = [&prng](const SegmentStatsV7&, int nn, const BalanceParamsV7&) {
                    return 1 + static_cast<int>(prng() % static_cast<unsigned>(std::max(1, nn - 3)));
                };
                const int L0 = 1 + static_cast<int>(prng() % static_cast<unsigned>(std::max(1, n - 3)));

                const size_t N = static_cast<size_t>(n) * n * n;
                Grid u(n), tmp(n);
                std::vector<float> da(N, 0.f), db(N, 0.f);
                bool ok = true;
                for (int rep = 0; rep < 2; ++rep) {  // jak driver: powtórzenia na tych samych buforach
                    std::vector<float> init(N, 0.f);
                    for (int z = 1; z < n - 1; ++z)
                        for (int y = 1; y < n - 1; ++y)
                            for (int x = 1; x < n - 1; ++x) init[(static_cast<size_t>(z) * n + y) * n + x] = D(drng);
                    u.data = init;
                    std::memcpy(da.data(), u.ptr(), N * 4);  // jak v7: cała siatka na kartę
                    std::vector<SegmentStatsV7> log;
                    {
                        EmuStreams be(n, 0.1f, bp.seg_max, da.data(), db.data(), 7u * seed + 3u * rep + n, max_us);
                        run_balanced_v7(be, u, tmp, n, L0, steps, 0.1f, 3, bp, random_policy, log);
                        const HybridSplit sp = make_split(n, log.back().cpu_layers);
                        std::memcpy(u.ptr() + sp.offset(1), be.dcur + sp.offset(1), (sp.zc - 1) * sp.layer_elems() * 4);
                        badw += be.bad_waits;
                        unsynced += be.unsynced_migrations;
                        migrations += be.migrations;
                    }
                    std::vector<float> ra = init, rb(N, 0.f);
                    for (int s = 0; s < steps; ++s) {
                        ref_range(ra.data(), rb.data(), n, 0.1f, 1, n - 1);
                        std::swap(ra, rb);
                    }
                    if (std::memcmp(u.ptr(), ra.data(), N * 4)) ok = false;
                }
                ++total;
                if (!ok) {
                    ++fails;
                    if (fails <= 5) std::printf("  BLAD: n=%d steps=%d seed=%d\n", n, steps, seed);
                }
            }
    std::printf("A. mechanizm: %d przypadkow, niezgodnych: %d, przeniesien warstw: %d, "
                "oczekiwan na niezapisane zdarzenie: %d, przeniesien bez synchronizacji: %d -> %s\n",
                total, fails, migrations, badw, unsynced,
                (fails || badw || unsynced || migrations == 0) ? "BLAD" : "OK, IDENTYCZNE BIT W BIT");
    return (fails || badw || unsynced || migrations == 0) ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------- część B
struct Model {  // czasy [ms] w funkcji liczby warstw CPU L
    const char* name;
    int n;
    double gpu_per_layer, gpu_fixed, cpu_per_layer, cpu_fixed;
    double gpu(int L) const { return gpu_per_layer * (n - 2 - L) + gpu_fixed; }
    double cpu(int L) const { return cpu_per_layer * L + cpu_fixed; }
};

static int test_policy() {
    const double m = BalanceParamsV7().margin;
    // MICHAL_PC, n = 512 (v6.md): GPU 3,69 ms / 510 warstw + kernel brzegowy 0,017 ms;
    // CPU 0,099 ms na warstwę + ~0,084 ms dopłaty za osobno liczoną warstwę brzegową.
    const Model models[] = {
        {"MICHAL_PC n=512", 512, 3.69 / 510, 0.017, 0.099, 0.084},
        {"MICHAL_PC n=768 (x2,25 na warstwe)", 768, 2.25 * 3.69 / 510, 0.03, 2.25 * 0.099, 0.19},
        {"CPU 2x szybszy", 512, 3.69 / 510, 0.017, 0.050, 0.042},
        {"CPU 4x wolniejszy", 512, 3.69 / 510, 0.017, 0.396, 0.336},
    };
    int fails = 0;
    std::printf("B. polityka (zapas %.0f%%): model | L* (ciagle) | start -> koniec [zmian w ostatnich 20 seg.] dla szumu 0/3/8%%\n",
                100 * m);
    for (const Model& md : models) {
        const int N = md.n - 2;
        // L* – ciągłe rozwiązanie cpu(L) = (1 − m)·gpu(L)
        const double Lstar = ((1 - m) * (md.gpu_per_layer * N + md.gpu_fixed) - md.cpu_fixed) /
                             (md.cpu_per_layer + (1 - m) * md.gpu_per_layer);
        std::printf("   %-36s L* = %6.2f |", md.name, Lstar);
        for (int start : {1, 31, 150, N - 1}) {
            for (double noise : {0.0, 0.03, 0.08}) {
                std::mt19937 rng(1234 + start);
                std::uniform_real_distribution<double> U(-noise, noise);
                BalanceParamsV7 bp;
                BalancerV7 policy;
                int L = std::clamp(start, 1, md.n - 3);
                int changes_late = 0;
                for (int seg = 0; seg < 60; ++seg) {
                    SegmentStatsV7 st;
                    st.cpu_layers = L;
                    st.gpu_layers = N - L;
                    st.gpu_s = md.gpu(L) * (1 + U(rng)) * 1e-3;
                    st.cpu_s = md.cpu(L) * (1 + U(rng)) * 1e-3;
                    const int next = policy(st, md.n, bp);
                    if (seg >= 40 && next != L) ++changes_late;
                    L = next;
                }
                // Tolerancja: pas histerezy + wpływ szumu na pierwszy pomiar po zmianie (≈ L*·szum).
                const double tol = 1.0 + bp.hysteresis * Lstar + 1.5 * noise * Lstar + 1e-9;
                // Najważniejszy warunek: w punkcie końcowym CPU średnio nie jest wolniejsze od GPU
                // (inaczej karta czeka – krawędź z v6). Sprawdzany dla szumu ≤ 3% (8% to przypadek skrajny).
                const bool safe = noise > 0.05 || md.cpu(L) <= md.gpu(L);
                // Szum ≤ 3% (realny: średnie z 100 kroków w v6 różniły się o ~±2%): najwyżej 1 zmiana w ostatnich
                // 20 segmentach. Szum 8% (skrajny): wahania ograniczone – najwyżej 8 zmian.
                const int max_late = noise > 0.05 ? 8 : 1;
                const bool ok = std::fabs(L - Lstar) <= tol && changes_late <= max_late && safe;
                if (!ok) ++fails;
                if (noise == 0.0) std::printf(" %d->", start);
                std::printf("%d[%d]%s", L, changes_late, ok ? "" : "!");
                std::printf(noise == 0.08 ? " " : "/");
            }
        }
        std::printf("\n");
    }
    std::printf("   -> %s\n", fails ? "BLAD (! = poza tolerancja, oscyluje albo CPU wolniejsze od GPU)"
                                  : "OK: zbiega do L* z kazdego startu, bez oscylacji, CPU nie wolniejsze od GPU");
    return fails ? 1 : 0;
}

int main(int argc, char** argv) {
    const int seeds = argc > 1 ? std::atoi(argv[1]) : 3;
    const int max_us = argc > 2 ? std::atoi(argv[2]) : 200;
    int rc = 0;
    rc |= test_mechanism(seeds, max_us);
    rc |= test_policy();
    return rc;
}
