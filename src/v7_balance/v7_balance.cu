// v7 – hybryda CPU + GPU z automatycznym doborem podziału
//
// BAZA:     v6 (protokół wymiany w tle, src/v6_overlap/overlap_v6.hpp – bez zmian).
// PROBLEM:  v6 daje +4,6–5,1% względem v4, ale tylko przy właściwym podziale: optimum leży tuż przed ostrą
//           krawędzią (n = 512: L = 32 → +4,6%, L = 34 → −0,8%; docs/iteracje/v6.md, sekcja 4.3), a położenie
//           krawędzi zależy od rozmiaru siatki, liczby wątków i komputera. Dobieranie go ręcznie przeglądem
//           dla każdego przypadku jest niepraktyczne.
// ZMIANA:   src/v7_balance/balance_v7.hpp – obliczenia segmentami (10–80 kroków), po każdym segmencie
//           polityka liczy z pomiarów czas na warstwę na GPU i CPU i wybiera podział, przy którym CPU kończy
//           ~7% wcześniej niż GPU (zapas, nie równowaga – Siklósi i in. [6], v6.md 4.3). Przy zmianie
//           granicy przenoszone są warstwy między RAM a kartą.
// PARAMETRY: --cpu-layers L – podział początkowy (domyślnie 6%, jak v6; 0 = samo GPU, bez doboru),
//           --margin M – zapas CPU (domyślnie 0,07), --threads, --block, --zchunk – jak v6.
// POPRAWNOŚĆ: jak v6; przenoszenie warstw przetestowane bez karty (tests/test_v7_balance.cpp).
// WYNIK:    docs/iteracje/v7.md

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "balance_v7.hpp"
#include "cpu_slab_v5.hpp"
#include "cuda_backend_v7.cuh"
#include "cuda_utils.cuh"
#include "device_grids.cuh"
#include "driver.hpp"
#include "hybrid_split.hpp"
#include "timer.hpp"

constexpr double V7_CPU_FRACTION_DEFAULT = 0.06;  // start jak v6
constexpr int V7_CPU_THREADS_DEFAULT = 2;
constexpr int V7_CPU_BLOCK_DEFAULT = 64;

static DeviceGrids g_dev;

static std::string csv_with_suffix(const std::string& csv, const std::string& suffix) {
    const std::string ext = ".csv";
    if (csv.size() > ext.size() && csv.compare(csv.size() - ext.size(), ext.size(), ext) == 0)
        return csv.substr(0, csv.size() - ext.size()) + suffix + ".csv";
    return csv + suffix + ".csv";
}

static std::ofstream open_csv(const std::string& path, const char* header) {
    std::ifstream probe(path);
    const bool need_header = !probe.good();
    probe.close();
    std::ofstream f(path, std::ios::app);
    if (f && need_header) f << header << '\n';
    return f;
}

static SimResult simulate_v7(Grid& u, Grid& tmp, const Params& p) {
    print_gpu_info_once();
    const int n = p.n;
    const int cpu0 = p.cpu_layers >= 0 ? p.cpu_layers
                                       : static_cast<int>(std::lround(V7_CPU_FRACTION_DEFAULT * (n - 2)));
    const bool balance = cpu0 > 0 && n >= 4;  // 0 warstw CPU = samo GPU, bez doboru
    const int zchunk = p.zchunk > 0 ? p.zchunk : V4_ZCHUNK_DEFAULT;
    const int block = p.block > 0 ? p.block : V7_CPU_BLOCK_DEFAULT;
    const int threads = cpu_set_threads_v5(p.threads > 0 ? p.threads : V7_CPU_THREADS_DEFAULT);
    BalanceParamsV7 bp;
    if (p.margin >= 0.0) bp.margin = p.margin;
    const size_t LB = static_cast<size_t>(n) * n * sizeof(float);

    static bool printed = false;
    if (!printed) {
        printed = true;
        std::printf("v7: start CPU = %d warstw z %d, dobor podzialu: %s (zapas CPU %.0f%%, segmenty %d-%d krokow), "
                    "CPU: %d watki, blok y %d; GPU: odcinek z %d\n",
                    cpu0, n - 2, balance ? "TAK" : "NIE (samo GPU)", 100.0 * bp.margin, bp.seg_min, bp.seg_max,
                    threads, block, zchunk);
    }

    SimResult res;
    res.threads = balance ? threads : 0;
    Timer tt;

    // 1. CPU → GPU (raz): cała siatka – granica może się przesuwać, a karta i tak trzyma obie tablice w całości.
    g_dev.ensure(u.size());
    tt.reset();
    CUDA_CHECK(cudaMemcpy(g_dev.a, u.ptr(), u.bytes(), cudaMemcpyHostToDevice));
    res.transfer_s += tt.seconds();

    // 2. Kroki czasu.
    CudaBackendV7 be(n, p.r, zchunk, balance ? bp.seg_max : p.steps, g_dev.a, g_dev.b);
    std::vector<SegmentStatsV7> log;
    // Przypięcie pasa wymiany PRZED pomiarem czasu – jak w v5/v6 (cudaHostRegister 68 MB trwa kilka ms;
    // pierwszy pomiar v7 miał przez to +0,3 ms na krok w pierwszym segmencie – docs/iteracje/v7.md 4.2).
    // run_balanced_v7 woła on_split_change jeszcze raz, ale pas jest już przypięty, więc nic nie robi.
    if (balance) be.on_split_change(make_split(n, std::clamp(cpu0, 1, n - 3)), u, tmp);
    Timer tloop;
    if (balance) {
        run_balanced_v7(be, u, tmp, n, cpu0, p.steps, p.r, block, bp, BalancerV7(), log);
    } else {
        HostTimesV6 ht;
        run_steps_v6(be, u, tmp, make_split(n, 0), p.steps, p.r, block, ht);
    }
    res.compute_s = tloop.seconds();
    const int cpu_final = balance ? log.back().cpu_layers : 0;
    const HybridSplit sp_final = make_split(n, cpu_final);

    // 3. GPU → CPU (raz): wyniki karty, warstwy [1, zc) końcowego podziału. Najpierw zwalniamy przypięty pas –
    //    kopia wielu warstw, która zaczyna się w przypiętym pasie i z niego wychodzi, kończy się błędem
    //    (cuda_backend_v7.cuh, for_each_chunk).
    const bool was_pinned = be.pinned();
    const int repins = be.repins();
    be.unpin();
    tt.reset();
    CUDA_CHECK(cudaMemcpy(u.ptr() + sp_final.offset(1), be.dcur() + sp_final.offset(1),
                          (sp_final.zc - 1) * LB, cudaMemcpyDeviceToHost));
    res.transfer_s += tt.seconds();

    // Podsumowanie: przebieg doboru i średnie na krok.
    double gpu = 0, cpu = 0, wait = 0;
    for (const auto& st : log) {
        gpu += st.gpu_s * st.steps;
        cpu += st.cpu_s * st.steps;
        wait += st.wait_s * st.steps;
    }
    const double k = 1e3 / p.steps;
    const double step_ms = res.compute_s * k;
    if (balance) {
        std::printf("  [v7] podzial (warstwy CPU x kroki):");
        for (size_t i = 0; i < log.size(); ++i)
            std::printf("%s %dx%d", i ? " ->" : "", log[i].cpu_layers, log[i].steps);
        std::printf("\n  [v7] na krok: GPU %.3f ms | CPU %.3f ms (czeka %.3f) | caly krok %.3f ms | "
                    "przeniesienia: %d (%d warstw) | koncowe L = %d | pinned: %s (przypiec: %d)\n",
                    gpu * k, cpu * k, wait * k, step_ms, be.migrations(), be.migrated_layers(), cpu_final,
                    was_pinned ? "tak" : "NIE", repins);
    } else {
        std::printf("  [v7] samo GPU: caly krok %.3f ms\n", step_ms);
    }

    static int call = 0;
    if (!p.csv.empty()) {
        // Jeden wiersz na wywołanie: końcowy podział i średnie.
        std::ofstream f = open_csv(csv_with_suffix(p.csv, "_etapy"),
                                   "version,machine,n,steps,cpu_start,cpu_final,threads,block,zchunk,margin,call,"
                                   "segments,migrations,migrated_layers,gpu_ms,cpu_ms,cpu_wait_ms,step_ms");
        if (f)
            f << "v7," << p.machine << ',' << n << ',' << p.steps << ',' << cpu0 << ',' << cpu_final << ','
              << threads << ',' << block << ',' << zchunk << ',' << bp.margin << ',' << call << ',' << log.size()
              << ',' << be.migrations() << ',' << be.migrated_layers() << ',' << gpu * k << ',' << cpu * k << ','
              << wait * k << ',' << step_ms << '\n';
        // Wiersz na segment: przebieg doboru (do wykresu zbieżności).
        std::ofstream g = open_csv(csv_with_suffix(p.csv, "_podzial"),
                                   "version,machine,n,cpu_start,margin,call,segment,start_step,steps,cpu_layers,"
                                   "gpu_ms,cpu_ms,cpu_wait_ms,wall_ms");
        if (g)
            for (size_t i = 0; i < log.size(); ++i)
                g << "v7," << p.machine << ',' << n << ',' << cpu0 << ',' << bp.margin << ',' << call << ',' << i
                  << ',' << log[i].start_step << ',' << log[i].steps << ',' << log[i].cpu_layers << ','
                  << log[i].gpu_s * 1e3 << ',' << log[i].cpu_s * 1e3 << ',' << log[i].wait_s * 1e3 << ','
                  << log[i].wall_s * 1e3 << '\n';
    }
    ++call;
    return res;
}

int main(int argc, char** argv) {
    return run_main("v7", argc, argv, simulate_v7);
}
