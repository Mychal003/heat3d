// v6 – hybryda CPU + GPU, wymiana warstw brzegowych w tle obliczeń
//
// BAZA:     v5 (src/v5_hybrid/v5_hybrid.cu): ten sam podział siatki, kernel v4, kod CPU z v2b.
// PROBLEM:  v5 nie jest szybsze od v4 przy żadnym podziale (docs/iteracje/v5.md, sekcja 4.1).
//           Odciążenie GPU daje ~0,2 ms na krok, a po każdym kroku jest ~0,26 ms, w których nic nie liczy
//           (Nsight Systems, v5.md sekcja 5): CPU zleca kopie (80 µs), kopie 2 × 1 MB (113 µs), CPU budzi się
//           po synchronizacji i zleca kolejny kernel (70 µs). Do tego przy wyrównanym podziale każdy krok
//           czeka na wolniejsze z urządzeń, a ich czasy się wahają.
// ZMIANA:   protokół z src/v6_overlap/overlap_v6.hpp:
//           1. każde urządzenie liczy NAJPIERW swoją warstwę brzegową, od razu wysyła ją drugiemu
//              (osobne strumienie CUDA na kopie, pamięć pinned – Harris [5]), a potem liczy wnętrze –
//              kopie idą w tle,
//           2. brak synchronizacji co krok: zależności między krokami wyrażone zdarzeniami CUDA.
//              GPU czeka tylko na jedną warstwę z CPU, CPU – na jedną warstwę z GPU; wnętrze plastra GPU
//              w kolejnym kroku jest zlecane od razu, bez czekania na wątek CPU.
// PARAMETRY: jak v5: --cpu-layers L (domyślnie 6% warstw – z v5: optimum z zapasem dla CPU),
//           --threads T (2), --block B (64), --zchunk Z (32).
// POPRAWNOŚĆ: ten sam wzór co v0; część GPU różni się o ~1e-7 (FMA), jak v3–v5. Protokół przetestowany bez
//           karty emulatorem strumieni z losowymi opóźnieniami (docs/iteracje/v6.md, sekcja 2).
// WYNIK:    docs/iteracje/v6.md

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <nvtx3/nvToolsExt.h>

#include "cpu_slab_v5.hpp"
#include "cuda_utils.cuh"
#include "device_grids.cuh"
#include "driver.hpp"
#include "hybrid_split.hpp"
#include "kernel_v4.cuh"
#include "overlap_v6.hpp"

constexpr double V6_CPU_FRACTION_DEFAULT = 0.06;  // v5.md 4.1: optimum z zapasem (CPU ~15–20% szybsze od GPU)
constexpr int V6_CPU_THREADS_DEFAULT = 2;
constexpr int V6_CPU_BLOCK_DEFAULT = 64;

static DeviceGrids g_dev;

// Jak w v5: zablokowanie (pinned) pasa 2 warstw wymiany w RAM.
struct PinnedRegionV6 {
    void* ptr = nullptr;
    bool ok = false;
    void pin(void* p, size_t bytes) {
        if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            ptr = p;
            ok = true;
        } else {
            (void)cudaGetLastError();
        }
    }
    ~PinnedRegionV6() {
        if (ok) cudaHostUnregister(ptr);
    }
};

// Operacje na karcie dla protokołu run_steps_v6 (overlap_v6.hpp).
class CudaBackendV6 {
public:
    CudaBackendV6(int n, float r, int zchunk, int steps, float* d_cur, float* d_nxt)
        : n_(n), r_(r), zchunk_(zchunk), dcur_(d_cur), dnxt_(d_nxt),
          layer_bytes_(static_cast<size_t>(n) * n * sizeof(float)) {
        for (int k = 0; k < ST_COUNT; ++k) CUDA_CHECK(cudaStreamCreate(&st_[k]));
        // Osobne zdarzenie dla każdego kroku i rodzaju – można je odczytać po zakończeniu obliczeń
        // (pomiar czasu kerneli i kopii w każdym kroku), a zależności nigdy nie trafią na „stary” zapis.
        for (int k = 0; k < EV_COUNT; ++k) {
            ev_[k].resize(steps);
            for (auto& e : ev_[k]) CUDA_CHECK(cudaEventCreate(&e));
        }
    }
    ~CudaBackendV6() {
        for (int k = 0; k < EV_COUNT; ++k)
            for (auto& e : ev_[k]) cudaEventDestroy(e);
        for (int k = 0; k < ST_COUNT; ++k) cudaStreamDestroy(st_[k]);
    }

    void gpu_stencil(StreamV6 s, int z0, int z1) {
        launch_stencil_v4(dcur_, dnxt_, n_, r_, z0, z1, zchunk_, st_[s]);
        CUDA_CHECK(cudaGetLastError());
    }
    void copy_to_host(StreamV6 s, int z, float* host_nxt) {
        const size_t off = static_cast<size_t>(z) * n_ * n_;
        CUDA_CHECK(cudaMemcpyAsync(host_nxt + off, dnxt_ + off, layer_bytes_, cudaMemcpyDeviceToHost, st_[s]));
    }
    void copy_to_device(StreamV6 s, int z, const float* host_nxt) {
        const size_t off = static_cast<size_t>(z) * n_ * n_;
        CUDA_CHECK(cudaMemcpyAsync(dnxt_ + off, host_nxt + off, layer_bytes_, cudaMemcpyHostToDevice, st_[s]));
    }
    void record(StreamV6 s, EvKindV6 k, int step) { CUDA_CHECK(cudaEventRecord(ev_[k][step], st_[s])); }
    void stream_wait(StreamV6 s, EvKindV6 k, int step) { CUDA_CHECK(cudaStreamWaitEvent(st_[s], ev_[k][step], 0)); }
    void host_wait(EvKindV6 k, int step) { CUDA_CHECK(cudaEventSynchronize(ev_[k][step])); }
    // Windows (WDDM) potrafi przetrzymać zlecenia w buforze sterownika – cudaStreamQuery wysyła je do karty
    // od razu (jak w v5). „Jeszcze liczy” (cudaErrorNotReady) to nie błąd.
    void flush(StreamV6 s) {
        const cudaError_t q = cudaStreamQuery(st_[s]);
        if (q == cudaErrorNotReady) (void)cudaGetLastError();
        else CUDA_CHECK(q);
    }
    void swap_device() { std::swap(dcur_, dnxt_); }
    void sync_all() {
        for (int k = 0; k < ST_COUNT; ++k) CUDA_CHECK(cudaStreamSynchronize(st_[k]));
    }
    void range_push(const char* name) { nvtxRangePushA(name); }
    void range_pop() { nvtxRangePop(); }

    float* dcur() const { return dcur_; }
    // Czas [s] między zdarzeniami a i b kroku `step` (po sync_all).
    double elapsed(EvKindV6 a, EvKindV6 b, int step) const {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[a][step], ev_[b][step]));
        return ms / 1e3;
    }

private:
    int n_;
    float r_;
    int zchunk_;
    float* dcur_;
    float* dnxt_;
    size_t layer_bytes_;
    cudaStream_t st_[ST_COUNT];
    std::vector<cudaEvent_t> ev_[EV_COUNT];
};

static std::string breakdown_csv_path(const std::string& csv) {
    const std::string ext = ".csv";
    if (csv.size() > ext.size() && csv.compare(csv.size() - ext.size(), ext.size(), ext) == 0)
        return csv.substr(0, csv.size() - ext.size()) + "_etapy.csv";
    return csv + "_etapy.csv";
}

static SimResult simulate_v6(Grid& u, Grid& tmp, const Params& p) {
    print_gpu_info_once();
    const int n = p.n;
    const int cpu_req = p.cpu_layers >= 0
                            ? p.cpu_layers
                            : static_cast<int>(std::lround(V6_CPU_FRACTION_DEFAULT * (n - 2)));
    const HybridSplit sp = make_split(n, cpu_req);
    const int zchunk = p.zchunk > 0 ? p.zchunk : V4_ZCHUNK_DEFAULT;
    const int block = p.block > 0 ? p.block : V6_CPU_BLOCK_DEFAULT;
    const int threads = cpu_set_threads_v5(p.threads > 0 ? p.threads : V6_CPU_THREADS_DEFAULT);
    const size_t LB = sp.layer_elems() * sizeof(float);

    PinnedRegionV6 pin_u, pin_t;
    if (sp.hybrid()) {
        pin_u.pin(u.ptr() + sp.offset(sp.layer_to_host()), 2 * LB);
        pin_t.pin(tmp.ptr() + sp.offset(sp.layer_to_host()), 2 * LB);
    }
    const bool pinned = pin_u.ok && pin_t.ok;

    static bool printed = false;
    if (!printed) {
        printed = true;
        std::printf("v6: GPU warstwy z [1, %d) = %d, CPU [%d, %d) = %d warstw (%.1f%%), CPU: %d watki, blok y %d; "
                    "GPU: odcinek z %d; wymiana w tle: %s\n",
                    sp.zc, sp.gpu_layers(), sp.zc, n - 1, sp.cpu_layers(), 100.0 * sp.cpu_layers() / (n - 2),
                    threads, block, zchunk,
                    !sp.hybrid() ? "brak (jedno urzadzenie)" : pinned ? "pinned" : "pamiec zwykla (pinned NIE zadzialalo)");
    }

    SimResult res;
    res.threads = sp.uses_cpu() ? threads : 0;
    Timer tt;

    // 1. CPU → GPU (raz): warstwy [0, zc].
    if (sp.uses_gpu()) {
        g_dev.ensure(u.size());
        tt.reset();
        CUDA_CHECK(cudaMemcpy(g_dev.a, u.ptr(), sp.upload_z1() * LB, cudaMemcpyHostToDevice));
        res.transfer_s += tt.seconds();
    }

    // 2. Kroki czasu – protokół z overlap_v6.hpp.
    CudaBackendV6 be(n, p.r, zchunk, p.steps, g_dev.a, g_dev.b);
    HostTimesV6 ht;
    Timer tloop;
    run_steps_v6(be, u, tmp, sp, p.steps, p.r, block, ht);
    res.compute_s = tloop.seconds();

    // 3. GPU → CPU (raz): warstwy [1, zc).
    if (sp.uses_gpu()) {
        tt.reset();
        CUDA_CHECK(cudaMemcpy(u.ptr() + sp.offset(sp.download_z0()), be.dcur() + sp.offset(sp.download_z0()),
                              (sp.download_z1() - sp.download_z0()) * LB, cudaMemcpyDeviceToHost));
        res.transfer_s += tt.seconds();
    }

    // Rozbicie czasu na krok (średnie). Kopie idą w tle – ich czas NIE dodaje się do kroku, jeśli nakładanie działa.
    double t_gpu = 0, t_gb = 0, t_d2h = 0, t_h2d = 0;
    if (sp.uses_gpu())
        for (int s = 0; s < p.steps; ++s) {
            t_gpu += be.elapsed(EV_G0, EV_G1, s);
            if (sp.hybrid()) {
                t_gb += be.elapsed(EV_G0, EV_B, s);
                t_d2h += be.elapsed(EV_D0, EV_D, s);
                t_h2d += be.elapsed(EV_H0, EV_H, s);
            }
        }
    const double k = 1e3 / p.steps;
    const double gpu_ms = t_gpu * k, gb_ms = t_gb * k, cpu_ms = ht.cpu_s * k, wait_ms = ht.wait_s * k;
    const double d2h_ms = t_d2h * k, h2d_ms = t_h2d * k, step_ms = res.compute_s * k;
    const double idle_ms = sp.uses_gpu() ? step_ms - gpu_ms : 0.0;
    std::printf("  [v6] na krok: GPU %.3f ms (brzeg %.3f) | CPU %.3f ms (czeka %.3f) | kopie w tle %.3f + %.3f ms"
                " | caly krok %.3f ms | GPU bezczynne %.3f ms\n",
                gpu_ms, gb_ms, cpu_ms, wait_ms, d2h_ms, h2d_ms, step_ms, idle_ms);

    static int call = 0;
    if (!p.csv.empty()) {
        const std::string path = breakdown_csv_path(p.csv);
        std::ifstream probe(path);
        const bool header = !probe.good();
        probe.close();
        std::ofstream f(path, std::ios::app);
        if (f) {
            if (header)
                f << "version,machine,n,steps,cpu_layers,gpu_layers,threads,block,zchunk,pinned,call,"
                     "gpu_ms,gpu_boundary_ms,cpu_ms,cpu_wait_ms,d2h_ms,h2d_ms,step_ms,gpu_idle_ms\n";
            f << "v6," << p.machine << ',' << n << ',' << p.steps << ',' << sp.cpu_layers() << ','
              << sp.gpu_layers() << ',' << threads << ',' << block << ',' << zchunk << ',' << (pinned ? 1 : 0)
              << ',' << call << ',' << gpu_ms << ',' << gb_ms << ',' << cpu_ms << ',' << wait_ms << ','
              << d2h_ms << ',' << h2d_ms << ',' << step_ms << ',' << idle_ms << '\n';
        }
    }
    ++call;
    return res;
}

int main(int argc, char** argv) {
    return run_main("v6", argc, argv, simulate_v6);
}
