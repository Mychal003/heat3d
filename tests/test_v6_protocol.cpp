// Test protokołu v6 BEZ KARTY GRAFICZNEJ (docs/iteracje/v6.md, sekcja 2).
//
// Uruchamia run_steps_v6 z src/v6_overlap/overlap_v6.hpp – DOKŁADNIE ten kod, który w heat_v6 steruje kartą –
// z emulatorem strumieni CUDA (tests/emu_streams.hpp) zamiast prawdziwej karty. Losowe opóźnienia wymuszają
// różne kolejności wykonania; brakująca zależność daje wtedy zły wynik. Wynik porównywany bit w bit
// z krokiem wzorcowym; jak w driverze – kilka powtórzeń na tych samych buforach.
//
// Użycie: test_v6_protocol [liczba_losowan=3] [max_opoznienie_us=300]
// Dodatkowo (Linux): zbudować z -fsanitize=thread – ThreadSanitizer wykrywa wyścigi nawet przy dobrym wyniku.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "emu_streams.hpp"
#include "overlap_v6.hpp"

int main(int argc, char** argv) {
    const int seeds = argc > 1 ? std::atoi(argv[1]) : 3;
    const int max_us = argc > 2 ? std::atoi(argv[2]) : 300;
    std::mt19937 drng(11);
    std::uniform_real_distribution<float> D(0.f, 1.f);
    int fails = 0, total = 0, badw = 0;
    for (int n : {4, 6, 12, 33}) {
        const std::vector<int> cls = {0, 1, 2, (n - 2) / 2, n - 4, n - 3, n - 2};
        for (int cl : cls)
            for (int steps : {1, 2, 3, 6})
                for (int seed = 0; seed < seeds; ++seed) {
                    const size_t N = static_cast<size_t>(n) * n * n;
                    const HybridSplit sp = make_split(n, cl);
                    Grid u(n), tmp(n);
                    std::vector<float> da(N, 0.f), db(N, 0.f);  // "pamięć karty" – trwa między powtórzeniami
                    bool ok = true;
                    for (int rep = 0; rep < 2; ++rep) {
                        std::vector<float> init(N, 0.f);
                        for (int z = 1; z < n - 1; ++z)
                            for (int y = 1; y < n - 1; ++y)
                                for (int x = 1; x < n - 1; ++x) init[(static_cast<size_t>(z) * n + y) * n + x] = D(drng);
                        u.data = init;
                        if (sp.uses_gpu()) std::memcpy(da.data(), u.ptr(), sp.upload_z1() * sp.layer_elems() * 4);
                        HostTimesV6 ht;
                        {
                            EmuStreams be(n, 0.1f, steps, da.data(), db.data(), 1000u * seed + 17u * steps + cl + 7919u * rep,
                                          max_us);
                            run_steps_v6(be, u, tmp, sp, steps, 0.1f, 3, ht);
                            if (sp.uses_gpu())
                                std::memcpy(u.ptr() + sp.offset(1), be.dcur + sp.offset(1), (sp.zc - 1) * sp.layer_elems() * 4);
                            badw += be.bad_waits;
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
                        if (fails <= 5) std::printf("BLAD: n=%d L=%d steps=%d seed=%d\n", n, cl, steps, seed);
                    }
                }
    }
    std::printf("%d przypadkow, niezgodnych: %d, oczekiwan na niezapisane zdarzenie: %d -> %s\n", total, fails, badw,
                (fails || badw) ? "BLAD" : "WSZYSTKO IDENTYCZNE BIT W BIT");
    return (fails || badw) ? 1 : 0;
}
