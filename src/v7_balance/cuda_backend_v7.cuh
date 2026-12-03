#pragma once
// [v7] Operacje na karcie dla protokołu v6 (overlap_v6.hpp) i doboru podziału v7 (balance_v7.hpp).
// Kopia backendu z v6 (src/v6_overlap/v6_overlap.cu – v6 bez zmian) + operacje potrzebne w v7:
//   layers_to_host / layers_to_device – przeniesienie warstw przy zmianie podziału,
//   on_split_change – przypięcie (pinned) pasa wymiany w nowym miejscu,
//   gpu_time_sum – suma czasów kerneli z ostatniego segmentu (do polityki doboru).

#include <algorithm>
#include <utility>
#include <vector>

#include <nvtx3/nvToolsExt.h>

#include "cuda_utils.cuh"
#include "grid.hpp"
#include "hybrid_split.hpp"
#include "kernel_v4.cuh"
#include "overlap_v6.hpp"

// Przypięcie (pinned) fragmentu zwykłej pamięci – jak w v5/v6, ale z możliwością przeniesienia.
class PinnedBandV7 {
public:
    ~PinnedBandV7() { release(); }
    void pin(void* p, size_t bytes) {
        release();
        if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            ptr_ = p;
        } else {
            (void)cudaGetLastError();  // bez pinned – wolniej, ale poprawnie
            ptr_ = nullptr;
        }
    }
    void release() {
        if (ptr_) cudaHostUnregister(ptr_);
        ptr_ = nullptr;
    }
    bool ok() const { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
};

class CudaBackendV7 {
public:
    CudaBackendV7(int n, float r, int zchunk, int max_steps, float* d_cur, float* d_nxt)
        : n_(n), r_(r), zchunk_(zchunk), dcur_(d_cur), dnxt_(d_nxt),
          layer_bytes_(static_cast<size_t>(n) * n * sizeof(float)) {
        for (int k = 0; k < ST_COUNT; ++k) CUDA_CHECK(cudaStreamCreate(&st_[k]));
        for (int k = 0; k < EV_COUNT; ++k) {
            ev_[k].resize(max_steps);
            for (auto& e : ev_[k]) CUDA_CHECK(cudaEventCreate(&e));
        }
    }
    ~CudaBackendV7() {
        for (int k = 0; k < EV_COUNT; ++k)
            for (auto& e : ev_[k]) cudaEventDestroy(e);
        for (int k = 0; k < ST_COUNT; ++k) cudaStreamDestroy(st_[k]);
    }

    // --- operacje protokołu v6 (jak CudaBackendV6) ---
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
    void flush(StreamV6 s) {  // WDDM: wysłanie zleceń do karty od razu (jak v5/v6)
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

    // --- operacje v7 ---
    // Warstwy [z0, z1) aktualnej tablicy karty → RAM (po synchronizacji, kopia blokująca).
    void layers_to_host(int z0, int z1, float* host_cur) {
        if (z1 <= z0) return;
        nvtxRangePushA("v7: przeniesienie warstw GPU -> CPU");
        for_each_chunk(z0, z1, [&](int a, int b) {
            const size_t off = static_cast<size_t>(a) * n_ * n_;
            CUDA_CHECK(cudaMemcpy(host_cur + off, dcur_ + off, (b - a) * layer_bytes_, cudaMemcpyDeviceToHost));
        });
        nvtxRangePop();
        ++migrations_;
        migrated_layers_ += z1 - z0;
    }
    // Warstwy [z0, z1) z RAM → aktualna tablica karty.
    void layers_to_device(int z0, int z1, const float* host_cur) {
        if (z1 <= z0) return;
        nvtxRangePushA("v7: przeniesienie warstw CPU -> GPU");
        for_each_chunk(z0, z1, [&](int a, int b) {
            const size_t off = static_cast<size_t>(a) * n_ * n_;
            CUDA_CHECK(cudaMemcpy(dcur_ + off, host_cur + off, (b - a) * layer_bytes_, cudaMemcpyHostToDevice));
        });
        nvtxRangePop();
        ++migrations_;
        migrated_layers_ += z1 - z0;
    }
    // Zwolnienie przypiętego pasa (przed końcowym pobraniem wyniku – kopia wielu warstw, patrz for_each_chunk).
    void unpin() {
        pin_u_.release();
        pin_t_.release();
        pinned_ = false;
        pin_z0_ = pin_z1_ = 0;
    }
    // Nowy podział: pas wymiany (warstwy zc−1, zc) musi być przypięty (pinned) w obu tablicach RAM.
    // Przypinanie bywa wolne (na Windows nawet milisekundy), więc przypinamy szerszy pas ±PIN_HALF warstw
    // wokół granicy i przypinamy od nowa tylko wtedy, gdy granica z niego wyjdzie.
    void on_split_change(const HybridSplit& sp, Grid& u, Grid& tmp) {
        if (!sp.hybrid()) return;
        const int need0 = sp.layer_to_host(), need1 = sp.layer_to_device() + 1;  // [zc−1, zc]
        if (pinned_ && need0 >= pin_z0_ && need1 <= pin_z1_ && pin_a_ == u.ptr() && pin_b_ == tmp.ptr()) return;
        if (pinned_ && need0 >= pin_z0_ && need1 <= pin_z1_ && pin_a_ == tmp.ptr() && pin_b_ == u.ptr()) return;
        pin_z0_ = std::max(0, need0 - PIN_HALF);
        pin_z1_ = std::min(n_, need1 + PIN_HALF);
        const size_t off = static_cast<size_t>(pin_z0_) * n_ * n_;
        const size_t bytes = (pin_z1_ - pin_z0_) * layer_bytes_;
        pin_u_.pin(u.ptr() + off, bytes);
        pin_t_.pin(tmp.ptr() + off, bytes);
        pin_a_ = u.ptr();
        pin_b_ = tmp.ptr();
        pinned_ = pin_u_.ok() && pin_t_.ok();
        ++repins_;
    }
    // Suma czasów kerneli GPU (zdarzenia G0 → G1) z kroków 0..k−1 ostatniego segmentu [s].
    double gpu_time_sum(int k) const {
        double t = 0.0;
        for (int s = 0; s < k; ++s) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[EV_G0][s], ev_[EV_G1][s]));
            t += ms / 1e3;
        }
        return t;
    }
    double elapsed(EvKindV6 a, EvKindV6 b, int step) const {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[a][step], ev_[b][step]));
        return ms / 1e3;
    }

    float* dcur() const { return dcur_; }
    bool pinned() const { return pinned_; }
    int repins() const { return repins_; }
    int migrations() const { return migrations_; }
    int migrated_layers() const { return migrated_layers_; }

private:
    // Kopia wielu warstw RAM ↔ karta, której zakres RAM ZACZYNA SIĘ w przypiętym pasie i z niego wychodzi,
    // kończy się błędem „invalid argument” (zmierzone na RTX 3060 / Windows: sterownik po adresie początku
    // traktuje całą kopię jako pinned). Dlatego dzielimy zakres na kawałki: przed pasem, w pasie, za pasem.
    template <class F>
    void for_each_chunk(int z0, int z1, F f) const {
        if (!pin_u_.ok() && !pin_t_.ok()) {
            f(z0, z1);
            return;
        }
        const int cuts[4] = {z0, std::clamp(pin_z0_, z0, z1), std::clamp(pin_z1_, z0, z1), z1};
        for (int i = 0; i < 3; ++i)
            if (cuts[i + 1] > cuts[i]) f(cuts[i], cuts[i + 1]);
    }

    int n_;
    float r_;
    int zchunk_;
    float* dcur_;
    float* dnxt_;
    size_t layer_bytes_;
    cudaStream_t st_[ST_COUNT];
    std::vector<cudaEvent_t> ev_[EV_COUNT];
    static constexpr int PIN_HALF = 16;  // pas przypięty: ±16 warstw wokół granicy
    PinnedBandV7 pin_u_, pin_t_;
    bool pinned_ = false;
    int pin_z0_ = 0, pin_z1_ = 0;
    const float* pin_a_ = nullptr;
    const float* pin_b_ = nullptr;
    int repins_ = 0;
    int migrations_ = 0;
    int migrated_layers_ = 0;
};
