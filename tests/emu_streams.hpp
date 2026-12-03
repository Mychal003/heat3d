#pragma once
// Emulator strumieni CUDA na CPU – do testów protokołów v6/v7 BEZ KARTY GRAFICZNEJ.
//
// Udaje backend z overlap_v6.hpp / balance_v7.hpp:
//   * strumień = osobny wątek wykonujący zlecenia po kolei,
//   * "kernel" = krok wzorcowy (wzór v0) na zakresie warstw, kopie = memcpy,
//   * zdarzenia jak w CUDA: ponowny zapis zdarzenia kasuje jego stan „zaszło”; oczekiwanie dotyczy
//     ostatniego zapisu. Oczekiwanie na zdarzenie niezapisane w BIEŻĄCYM segmencie (od ostatniego sync_all)
//     liczymy jako błąd protokołu – CUDA by je po cichu zignorowała albo czekała na stary zapis,
//   * każda operacja karty i każdy fragment pracy CPU (range_push) – losowe opóźnienie, żeby wymusić
//     różne kolejności wykonania,
//   * [v7] przenoszenie warstw jest dozwolone tylko po pełnej synchronizacji – inaczej błąd.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "grid.hpp"
#include "hybrid_split.hpp"
#include "overlap_v6.hpp"

// Krok wzorcowy (wzór i kolejność działań jak v0) na warstwach [z0, z1).
inline void ref_range(const float* u, float* un, int n, float r, int z0, int z1) {
    const size_t sy = n, sz = static_cast<size_t>(n) * n;
    for (int z = z0; z < z1; ++z)
        for (int y = 1; y < n - 1; ++y)
            for (int x = 1; x < n - 1; ++x) {
                const size_t i = (static_cast<size_t>(z) * n + y) * n + x;
                un[i] = u[i] + r * (u[i - 1] + u[i + 1] + u[i - sy] + u[i + sy] + u[i - sz] + u[i + sz] - 6.0f * u[i]);
            }
}

class EmuStreams {
public:
    EmuStreams(int n, float r, int max_steps, float* d_cur, float* d_nxt, unsigned seed, int max_delay_us)
        : dcur(d_cur), dnxt(d_nxt), n_(n), r_(r), L_(static_cast<size_t>(n) * n), rng_(seed), max_us_(max_delay_us) {
        const size_t ns = max_steps > 0 ? static_cast<size_t>(max_steps) : 0;
        for (int k = 0; k < EV_COUNT; ++k) {
            rec_gen_[k].assign(ns, -1);
            done_[k].assign(ns, 0);
        }
        for (auto& q : qs_) q.th = std::thread([&q] { worker(q); });
    }
    ~EmuStreams() {
        for (auto& q : qs_) {
            {
                std::lock_guard<std::mutex> lk(q.m);
                q.stop = true;
            }
            q.cv.notify_all();
            q.th.join();
        }
    }

    // --- protokół v6 ---
    void gpu_stencil(StreamV6 s, int z0, int z1) {
        float* a = dcur;
        float* b = dnxt;
        enq(s, [=, this] { delay(); ref_range(a, b, n_, r_, z0, z1); });
    }
    void copy_to_host(StreamV6 s, int z, float* h) {
        float* d = dnxt;
        const size_t o = static_cast<size_t>(z) * L_;
        enq(s, [=, this] { delay(); std::memcpy(h + o, d + o, L_ * 4); });
    }
    void copy_to_device(StreamV6 s, int z, const float* h) {
        float* d = dnxt;
        const size_t o = static_cast<size_t>(z) * L_;
        enq(s, [=, this] { delay(); std::memcpy(d + o, h + o, L_ * 4); });
    }
    void record(StreamV6 s, EvKindV6 k, int st) {
        {
            std::lock_guard<std::mutex> lk(em_);
            rec_gen_[k][st] = gen_;
            done_[k][st] = 0;  // jak w CUDA: ponowny zapis – zdarzenie znów „jeszcze nie zaszło”
        }
        enq(s, [=, this] {
            {
                std::lock_guard<std::mutex> lk(em_);
                done_[k][st] = 1;
            }
            ecv_.notify_all();
        });
    }
    void stream_wait(StreamV6 s, EvKindV6 k, int st) {
        {
            std::lock_guard<std::mutex> lk(em_);
            if (rec_gen_[k][st] != gen_) { ++bad_waits; return; }
        }
        enq(s, [=, this] {
            std::unique_lock<std::mutex> lk(em_);
            ecv_.wait(lk, [&] { return done_[k][st] != 0; });
        });
    }
    void host_wait(EvKindV6 k, int st) {
        std::unique_lock<std::mutex> lk(em_);
        if (rec_gen_[k][st] != gen_) { ++bad_waits; return; }
        ecv_.wait(lk, [&] { return done_[k][st] != 0; });
    }
    void flush(StreamV6) {}
    void swap_device() { std::swap(dcur, dnxt); }
    void sync_all() {
        for (auto& q : qs_) {
            std::unique_lock<std::mutex> lk(q.m);
            q.cv.wait(lk, [&] { return q.q.empty() && !q.busy; });
        }
        std::lock_guard<std::mutex> lk(em_);
        ++gen_;  // nowy segment: zdarzenia z poprzedniego nie mogą już służyć do oczekiwania
    }
    void range_push(const char*) { delay(); }
    void range_pop() {}

    // --- v7 ---
    void layers_to_host(int z0, int z1, float* host_cur) {
        check_idle();
        const size_t o = static_cast<size_t>(z0) * L_;
        std::memcpy(host_cur + o, dcur + o, (z1 - z0) * L_ * 4);
        ++migrations;
    }
    void layers_to_device(int z0, int z1, const float* host_cur) {
        check_idle();
        const size_t o = static_cast<size_t>(z0) * L_;
        std::memcpy(dcur + o, host_cur + o, (z1 - z0) * L_ * 4);
        ++migrations;
    }
    void on_split_change(const HybridSplit&, Grid&, Grid&) { check_idle(); }
    double gpu_time_sum(int k) const { return 1e-3 * k; }

    float* dcur;
    float* dnxt;
    std::atomic<int> bad_waits{0};
    std::atomic<int> unsynced_migrations{0};
    int migrations = 0;

private:
    struct Q {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::function<void()>> q;
        bool stop = false;
        bool busy = false;
        std::thread th;
    };
    static void worker(Q& q) {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(q.m);
                q.cv.wait(lk, [&] { return q.stop || !q.q.empty(); });
                if (q.q.empty()) return;
                f = std::move(q.q.front());
                q.q.pop_front();
                q.busy = true;
            }
            f();
            {
                std::lock_guard<std::mutex> lk(q.m);
                q.busy = false;
            }
            q.cv.notify_all();
        }
    }
    void enq(StreamV6 s, std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(qs_[s].m);
            qs_[s].q.push_back(std::move(f));
        }
        qs_[s].cv.notify_all();
    }
    void check_idle() {
        for (auto& q : qs_) {
            std::lock_guard<std::mutex> lk(q.m);
            if (!q.q.empty() || q.busy) ++unsynced_migrations;
        }
    }
    void delay() {
        int us;
        {
            std::lock_guard<std::mutex> lk(rm_);
            us = std::uniform_int_distribution<int>(0, max_us_)(rng_);
        }
        // Aktywne czekanie zamiast sleep_for: na Windows sleep_for(µs) śpi w praktyce ~1–15 ms.
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(us)) std::this_thread::yield();
    }

    int n_;
    float r_;
    size_t L_;
    std::mutex em_;
    std::condition_variable ecv_;
    std::vector<int> rec_gen_[EV_COUNT];
    std::vector<char> done_[EV_COUNT];
    int gen_ = 0;
    Q qs_[ST_COUNT];
    std::mutex rm_;
    std::mt19937 rng_;
    int max_us_;
};
