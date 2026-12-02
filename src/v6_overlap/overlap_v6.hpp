#pragma once
// [v6] Protokół kroku hybrydy z wymianą w tle – kolejność operacji i zależności między nimi.
//
// Plik bez CUDA: szablon `run_steps_v6` dostaje „backend” z operacjami na karcie (kernel, kopie,
// zdarzenia, strumienie). Na karcie backendem jest CudaBackendV6 (v6_overlap.cu); w teście bez karty –
// emulator strumieni z losowymi opóźnieniami. Dzięki temu na CPU testujemy DOKŁADNIE ten kod, który
// steruje kartą – a w v6 największym ryzykiem są właśnie zależności (wyścigi danych).
//
// Podział jak w v5 (hybrid_split.hpp): GPU [1, zc), CPU [zc, n−1).
//   warstwa brzegowa GPU:  gb = zc−1   (potrzebna CPU)
//   warstwa brzegowa CPU:  cb = zc     (potrzebna GPU)
//
// Trzy strumienie CUDA (kolejki operacji wykonywane przez kartę niezależnie od siebie):
//   G – kernele, D – kopie karta → RAM (D2H), H – kopie RAM → karta (H2D).
// Zdarzenia (znaczniki w strumieniach) dla kroku s:
//   B[s] – kernel warstwy gb policzony,  D[s] – warstwa gb dotarła do RAM,  H[s] – warstwa cb dotarła na kartę,
//   G0/G1, D0, H0 – tylko do pomiaru czasu.
//
// Krok s (cur → nxt):
//   GPU (strumień G):  czekaj na H[s−1] (warstwa cb z CPU) i D[s−2] (*) → kernel gb → B[s] → kernel wnętrza [1, gb)
//   kopia (D):         czekaj na B[s] → kopia gb karta → RAM → D[s]
//   CPU:               czekaj na D[s−1] (warstwa gb z GPU) i H[s−2] (*) → policz cb → zleć kopię (H):
//                      czekaj na B[s−1] (*) → kopia cb RAM → karta → H[s] → CPU liczy wnętrze [cb+1, n−1)
//   zamiana tablic (wskaźniki) – bez czekania na kartę.
// (*) zależności „zapis po odczycie”: tablice są dwie i zamieniane co krok, więc w kroku s zapisujemy tę,
//     którą czytał krok s−1 (albo s−2). Trzeba poczekać, aż poprzedni odczyt się skończy:
//     D[s−2]: kernel gb kroku s nadpisuje warstwę gb, którą kopia z kroku s−2 czytała na karcie,
//     H[s−2]: CPU nadpisuje warstwę cb w RAM, którą kopia z kroku s−2 czytała,
//     B[s−1]: kopia H[s] nadpisuje na karcie warstwę cb, którą czytał kernel gb kroku s−1.
//     Test mutacyjny (docs/iteracje/v6.md, sekcja 2) pokazał, że te trzy są NADMIAROWE – wynikają pośrednio
//     z trzech podstawowych (H[s−1] dla G, B[s] dla D, D[s−1] dla CPU), np. kopia H[s] jest zlecana dopiero
//     po D[s−1], a D[s−1] następuje po B[s−1]. Zostawione jako tanie zabezpieczenie (oczekiwanie na zdarzenie,
//     które już zaszło, nic nie kosztuje) – na wypadek zmian protokołu w v7 (przesuwanie granicy podziału).
//
// Najważniejsze: nikt nie czeka na CAŁY krok drugiego urządzenia. GPU czeka tylko na jedną warstwę z CPU
// policzoną na POCZĄTKU poprzedniego kroku CPU (więc zwykle już dawno gotową), CPU – na jedną warstwę z GPU
// policzoną na początku kroku GPU. Kopie idą w tle, gdy oba urządzenia liczą wnętrza.

#include <utility>

#include "cpu_layer_v6.hpp"
#include "cpu_slab_v5.hpp"
#include "grid.hpp"
#include "hybrid_split.hpp"
#include "timer.hpp"

enum EvKindV6 { EV_G0, EV_B, EV_G1, EV_D0, EV_D, EV_H0, EV_H, EV_COUNT };
enum StreamV6 { ST_G, ST_D, ST_H, ST_COUNT };

struct HostTimesV6 {
    double cpu_s = 0.0;   // CPU liczy (brzeg + wnętrze)
    double wait_s = 0.0;  // CPU czeka na warstwę z GPU / na zakończenie kopii
};

// Backend musi dostarczyć:
//   gpu_stencil(StreamV6, z0, z1)              – kernel na warstwy [z0, z1) (dcur → dnxt)
//   copy_to_host(StreamV6, z, float* hnxt)     – warstwa z: dnxt → hnxt
//   copy_to_device(StreamV6, z, const float* hnxt) – warstwa z: hnxt → dnxt
//   record(StreamV6, EvKindV6, s), stream_wait(StreamV6, EvKindV6, s), host_wait(EvKindV6, s)
//   flush(StreamV6), swap_device(), sync_all(), range_push(const char*), range_pop()
template <class Backend>
void run_steps_v6(Backend& be, Grid& u, Grid& tmp, const HybridSplit& sp, int steps, float r, int block,
                  HostTimesV6& ht) {
    const int n = sp.n;

    // Przypadki brzegowe: jedno urządzenie – bez wymiany.
    if (!sp.uses_cpu()) {  // samo GPU: wszystkie kroki zlecone od razu (jak v4)
        for (int s = 0; s < steps; ++s) {
            be.record(ST_G, EV_G0, s);
            be.gpu_stencil(ST_G, 1, n - 1);
            be.record(ST_G, EV_G1, s);
            be.swap_device();
        }
        be.flush(ST_G);
        be.sync_all();
        return;
    }
    if (!sp.uses_gpu()) {  // samo CPU
        for (int s = 0; s < steps; ++s) {
            Timer tc;
            cpu_step_slab_v5(u.ptr(), tmp.ptr(), n, r, 1, n - 1, block);
            ht.cpu_s += tc.seconds();
            std::swap(u.data, tmp.data);
        }
        return;
    }

    const int gb = sp.zc - 1;  // warstwa brzegowa GPU
    const int cb = sp.zc;      // warstwa brzegowa CPU

    for (int s = 0; s < steps; ++s) {
        // --- GPU: najpierw warstwa brzegowa, potem wnętrze ---
        if (s >= 1) be.stream_wait(ST_G, EV_H, s - 1);  // warstwa cb z CPU (poprzedni krok) jest na karcie
        if (s >= 2) be.stream_wait(ST_G, EV_D, s - 2);  // (*) kopia z kroku s−2 skończyła czytać warstwę gb
        be.record(ST_G, EV_G0, s);
        be.gpu_stencil(ST_G, gb, gb + 1);
        be.record(ST_G, EV_B, s);
        be.gpu_stencil(ST_G, 1, gb);
        be.record(ST_G, EV_G1, s);
        be.flush(ST_G);

        // --- kopia warstwy gb na CPU, w tle ---
        be.stream_wait(ST_D, EV_B, s);
        be.record(ST_D, EV_D0, s);
        be.copy_to_host(ST_D, gb, tmp.ptr());
        be.record(ST_D, EV_D, s);
        be.flush(ST_D);

        // --- CPU: najpierw warstwa brzegowa ---
        {
            be.range_push("CPU: czeka");
            Timer tw;
            if (s >= 1) be.host_wait(EV_D, s - 1);  // warstwa gb z GPU (poprzedni krok) jest w RAM
            if (s >= 2) be.host_wait(EV_H, s - 2);  // (*) kopia z kroku s−2 skończyła czytać warstwę cb
            ht.wait_s += tw.seconds();
            be.range_pop();
        }
        be.range_push("CPU: brzeg");
        Timer tc;
        cpu_step_layer_v6(u.ptr(), tmp.ptr(), n, r, cb);
        ht.cpu_s += tc.seconds();
        be.range_pop();

        // --- kopia warstwy cb na kartę, w tle ---
        if (s >= 1) be.stream_wait(ST_H, EV_B, s - 1);  // (*) kernel gb kroku s−1 skończył czytać warstwę cb
        be.record(ST_H, EV_H0, s);
        be.copy_to_device(ST_H, cb, tmp.ptr());
        be.record(ST_H, EV_H, s);
        be.flush(ST_H);

        // --- CPU: wnętrze plastra (kopie i GPU pracują w tym czasie) ---
        be.range_push("CPU: wnetrze");
        tc.reset();
        cpu_step_slab_v5(u.ptr(), tmp.ptr(), n, r, cb + 1, n - 1, block);
        ht.cpu_s += tc.seconds();
        be.range_pop();

        // --- zamiana tablic: tylko wskaźniki, bez czekania na kartę ---
        be.swap_device();
        std::swap(u.data, tmp.data);
    }
    be.sync_all();  // koniec: czekamy na wszystkie strumienie
}
