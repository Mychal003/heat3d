// v5: pierwsza hybryda, CPU i GPU liczą jednocześnie, każde swoją część siatki (Siklósi i in. [6]).
// Przy liczeniu na samej karcie procesor stoi; ma ok. 7% jej mocy (docs/iteracje/v5.md).
// W każdym kroku karta liczy swój plaster kernelem v4, w tym czasie CPU liczy swój kodem v2b,
// a potem wymieniamy warstwy brzegowe przez pamięć pinned (Harris [5]). Wymiana celowo nie nakłada się
// na obliczenia, to zostawiamy na v6. Parametry: --cpu-layers, --threads, --block, --zchunk.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>

#include <nvtx3/nvToolsExt.h>  // znaczniki na osi czasu Nsight Systems (tylko nagłówek, bez bibliotek)

#include "cpu_slab_v5.hpp"
#include "cuda_utils.cuh"
#include "device_grids.cuh"
#include "driver.hpp"
#include "hybrid_split.hpp"
#include "kernel_v4.cuh"
#include "timer.hpp"

constexpr double V5_CPU_FRACTION_DEFAULT = 0.07;  // model z v2b.md 6.3 / v5.md 1
constexpr int V5_CPU_THREADS_DEFAULT = 2;         // najlepsze dla v2b na Ryzenie (v2b.md 6.2)
constexpr int V5_CPU_BLOCK_DEFAULT = 64;          // jw.

static DeviceGrids g_dev;

// Zablokowanie (pinned) fragmentu zwykłej pamięci na czas obliczeń – kopiowanie przez PCIe
// z pamięci pinned jest ~2× szybsze i może działać asynchronicznie (Harris [5]).
// Blokujemy tylko pas 2 warstw wymiany, a nie całe tablice (przy n = 1024 to by było 8 GB).
// Jeśli się nie uda – zostaje zwykła pamięć (wolniej, ale poprawnie).
struct PinnedRegion {
    void* ptr = nullptr;
    bool ok = false;
    void pin(void* p, size_t bytes) {
        if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            ptr = p;
            ok = true;
        } else {
            (void)cudaGetLastError();  // czyścimy błąd – działamy dalej bez pinned
        }
    }
    ~PinnedRegion() {
        if (ok) cudaHostUnregister(ptr);
    }
};

static std::string breakdown_csv_path(const std::string& csv) {
    const std::string ext = ".csv";
    if (csv.size() > ext.size() && csv.compare(csv.size() - ext.size(), ext.size(), ext) == 0)
        return csv.substr(0, csv.size() - ext.size()) + "_etapy.csv";
    return csv + "_etapy.csv";
}

static SimResult simulate_v5(Grid& u, Grid& tmp, const Params& p) {
    print_gpu_info_once();
    const int n = p.n;
    const int cpu_req = p.cpu_layers >= 0
                            ? p.cpu_layers
                            : static_cast<int>(std::lround(V5_CPU_FRACTION_DEFAULT * (n - 2)));
    const HybridSplit sp = make_split(n, cpu_req);
    const int zchunk = p.zchunk > 0 ? p.zchunk : V4_ZCHUNK_DEFAULT;
    const int block = p.block > 0 ? p.block : V5_CPU_BLOCK_DEFAULT;
    const int threads = cpu_set_threads_v5(p.threads > 0 ? p.threads : V5_CPU_THREADS_DEFAULT);

    static cudaStream_t stream = nullptr;
    static cudaEvent_t ev_k0, ev_k1, ev_x0, ev_x1;
    if (!stream) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaEventCreate(&ev_k0));
        CUDA_CHECK(cudaEventCreate(&ev_k1));
        CUDA_CHECK(cudaEventCreate(&ev_x0));
        CUDA_CHECK(cudaEventCreate(&ev_x1));
    }

    const size_t LB = sp.layer_elems() * sizeof(float);  // bajtów na warstwę

    // Pas 2 warstw wymiany (zc−1, zc) w obu tablicach komputera. Tablice zamieniamy po każdym kroku
    // (std::swap buforów), więc blokujemy pas w obu buforach.
    PinnedRegion pin_u, pin_t;
    if (sp.hybrid()) {
        pin_u.pin(u.ptr() + sp.offset(sp.layer_to_host()), 2 * LB);
        pin_t.pin(tmp.ptr() + sp.offset(sp.layer_to_host()), 2 * LB);
    }
    const bool pinned = pin_u.ok && pin_t.ok;

    static bool printed = false;
    if (!printed) {
        printed = true;
        std::printf("v5: GPU warstwy z [1, %d) = %d, CPU [%d, %d) = %d warstw (%.1f%%), CPU: %d watki, blok y %d; "
                    "GPU: odcinek z %d; wymiana: %s\n",
                    sp.zc, sp.gpu_layers(), sp.zc, n - 1, sp.cpu_layers(),
                    100.0 * sp.cpu_layers() / (n - 2), threads, block, zchunk,
                    !sp.hybrid() ? "brak (jedno urzadzenie)" : pinned ? "pinned" : "pamiec zwykla (pinned NIE zadzialalo)");
    }

    SimResult res;
    res.threads = sp.uses_cpu() ? threads : 0;
    Timer tt;

    // 1. CPU → GPU (raz): warstwy [0, zc] – plaster GPU i jego sąsiedzi.
    if (sp.uses_gpu()) {
        g_dev.ensure(u.size());
        tt.reset();
        CUDA_CHECK(cudaMemcpy(g_dev.a, u.ptr(), sp.upload_z1() * LB, cudaMemcpyHostToDevice));
        res.transfer_s += tt.seconds();
    }

    float* dcur = g_dev.a;
    float* dnxt = g_dev.b;
    double t_gpu = 0.0, t_cpu = 0.0, t_x = 0.0;

    // 2. Kroki czasu.
    Timer tloop;
    for (int s = 0; s < p.steps; ++s) {
        // 2.1 GPU: kernel na plaster [1, zc) – zlecenie wraca od razu, karta liczy w tle.
        if (sp.uses_gpu()) {
            CUDA_CHECK(cudaEventRecord(ev_k0, stream));
            launch_stencil_v4(dcur, dnxt, n, p.r, sp.gpu_z0(), sp.gpu_z1(), zchunk, stream);
            CUDA_CHECK(cudaGetLastError());  // błąd uruchomienia kernela
            CUDA_CHECK(cudaEventRecord(ev_k1, stream));
            // Windows (sterownik WDDM) potrafi przetrzymać zlecenia w buforze i wysłać je do karty
            // dopiero przy synchronizacji – wtedy GPU zaczęłoby liczyć PO części CPU, a nie równolegle.
            // cudaStreamQuery wymusza wysłanie zleceń teraz.
            const cudaError_t q = cudaStreamQuery(stream);
            if (q == cudaErrorNotReady) (void)cudaGetLastError();  // „jeszcze liczy” – to nie błąd
            else CUDA_CHECK(q);
        }

        // 2.2 CPU: plaster [zc, n−1), równolegle z kartą.
        if (sp.uses_cpu()) {
            nvtxRangePushA("CPU: plaster");
            Timer tc;
            cpu_step_slab_v5(u.ptr(), tmp.ptr(), n, p.r, sp.cpu_z0(), sp.cpu_z1(), block);
            t_cpu += tc.seconds();
            nvtxRangePop();
        }

        // 2.3 Wymiana warstw brzegowych w NOWEJ tablicy (po zakończeniu obu części).
        if (sp.hybrid()) {
            const int zh = sp.layer_to_host();
            const int zd = sp.layer_to_device();
            CUDA_CHECK(cudaEventRecord(ev_x0, stream));
            CUDA_CHECK(cudaMemcpyAsync(tmp.ptr() + sp.offset(zh), dnxt + sp.offset(zh), LB,
                                       cudaMemcpyDeviceToHost, stream));  // GPU → CPU: warstwa zc−1
            CUDA_CHECK(cudaMemcpyAsync(dnxt + sp.offset(zd), tmp.ptr() + sp.offset(zd), LB,
                                       cudaMemcpyHostToDevice, stream));  // CPU → GPU: warstwa zc
            CUDA_CHECK(cudaEventRecord(ev_x1, stream));
        }
        if (sp.uses_gpu()) {
            CUDA_CHECK(cudaStreamSynchronize(stream));  // czekamy na kernel i wymianę
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_k0, ev_k1));
            t_gpu += ms / 1e3;
            if (sp.hybrid()) {
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev_x0, ev_x1));
                t_x += ms / 1e3;
            }
        }

        // 2.4 Zamiana tablic – na karcie i w RAM.
        std::swap(dcur, dnxt);
        std::swap(u.data, tmp.data);
    }
    res.compute_s = tloop.seconds();  // całe kroki: obliczenia CPU i GPU + wymiana warstw

    // 3. GPU → CPU (raz): wyniki plastra GPU, warstwy [1, zc).
    if (sp.uses_gpu()) {
        tt.reset();
        CUDA_CHECK(cudaMemcpy(u.ptr() + sp.offset(sp.download_z0()), dcur + sp.offset(sp.download_z0()),
                              (sp.download_z1() - sp.download_z0()) * LB, cudaMemcpyDeviceToHost));
        res.transfer_s += tt.seconds();
    }

    // Rozbicie czasu jednego kroku: kto liczy ile i kto na kogo czeka.
    const double k = 1e3 / p.steps;
    const double gpu_ms = t_gpu * k, cpu_ms = t_cpu * k, x_ms = t_x * k, step_ms = res.compute_s * k;
    std::printf("  [v5] na krok: GPU %.3f ms | CPU %.3f ms | wymiana %.3f ms | caly krok %.3f ms",
                gpu_ms, cpu_ms, x_ms, step_ms);
    if (sp.hybrid())
        std::printf(" -> %s czeka ~%.3f ms\n", gpu_ms > cpu_ms ? "CPU" : "GPU", std::fabs(gpu_ms - cpu_ms));
    else
        std::printf("\n");

    // Rozbicie zapisywane do osobnego CSV (obok głównego): <plik>_etapy.csv.
    // Kolumna `call` numeruje wywołania: przy --warmup 1 wywołanie 0 to rozgrzewka.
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
                     "gpu_ms,cpu_ms,exchange_ms,step_ms\n";
            f << "v5," << p.machine << ',' << n << ',' << p.steps << ',' << sp.cpu_layers() << ','
              << sp.gpu_layers() << ',' << threads << ',' << block << ',' << zchunk << ',' << (pinned ? 1 : 0)
              << ',' << call << ',' << gpu_ms << ',' << cpu_ms << ',' << x_ms << ',' << step_ms << '\n';
        }
    }
    ++call;
    return res;
}

int main(int argc, char** argv) {
    return run_main("v5", argc, argv, simulate_v5);
}
