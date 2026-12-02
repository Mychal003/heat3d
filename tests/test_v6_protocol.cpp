// Test protokołu v6 BEZ KARTY GRAFICZNEJ (docs/iteracje/v6.md, sekcja 2).
//
// Uruchamia run_steps_v6 z src/v6_overlap/overlap_v6.hpp – DOKŁADNIE ten kod, który w heat_v6 steruje kartą –
// z emulatorem strumieni CUDA zamiast prawdziwej karty:
//   * strumień = osobny wątek wykonujący zlecenia po kolei,
//   * zdarzenia i oczekiwania działają jak w CUDA; oczekiwanie na zdarzenie, które nigdy nie zostało zapisane,
//     liczymy jako błąd protokołu (CUDA by je po cichu zignorowała),
//   * "kernel" = krok wzorcowy (v0) na zakresie warstw, kopie = memcpy, część CPU = prawdziwy kod CPU,
//   * każda operacja "karty" i każdy fragment pracy CPU dostaje losowe opóźnienie – to wymusza różne
//     kolejności wykonania; brakująca zależność daje wtedy zły wynik.
// Wynik porównywany bit w bit z krokiem wzorcowym; jak w driverze – kilka powtórzeń na tych samych buforach.
//
// Użycie: test_v6_protocol [liczba_losowan=3] [max_opoznienie_us=300]
// Dodatkowo (Linux): zbudować z -fsanitize=thread – ThreadSanitizer wykrywa wyścigi nawet przy dobrym wyniku.
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>
#include "overlap_v6.hpp"

static void ref_range(const float* u, float* un, int n, float r, int z0, int z1) {
  size_t sy = n, sz = (size_t)n * n;
  for (int z = z0; z < z1; ++z) for (int y = 1; y < n - 1; ++y) for (int x = 1; x < n - 1; ++x) {
    size_t i = ((size_t)z * n + y) * n + x;
    un[i] = u[i] + r * (u[i - 1] + u[i + 1] + u[i - sy] + u[i + sy] + u[i - sz] + u[i + sz] - 6.0f * u[i]);
  }
}

struct EmuBackend {
  int n; float r; float* dcur; float* dnxt; size_t L;
  std::mutex em; std::condition_variable ecv;
  std::vector<char> rec[EV_COUNT], done[EV_COUNT];
  std::atomic<int> bad_waits{0};
  struct Q { std::mutex m; std::condition_variable cv; std::deque<std::function<void()>> q; bool stop = false; int busy = 0; std::thread th; };
  Q qs[ST_COUNT];
  std::mutex rm; std::mt19937 rng; int max_us;
  EmuBackend(int n_, float r_, int steps, float* a, float* b, unsigned seed, int max_us_) : n(n_), r(r_), dcur(a), dnxt(b),
      L((size_t)n_ * n_), rng(seed), max_us(max_us_) {
    const size_t ns = steps > 0 ? static_cast<size_t>(steps) : 0;
    for (int k = 0; k < EV_COUNT; ++k) { rec[k].assign(ns, 0); done[k].assign(ns, 0); }
    for (auto& q : qs) q.th = std::thread([&q] {
      for (;;) {
        std::function<void()> f;
        {
          std::unique_lock lk(q.m);
          q.cv.wait(lk, [&] { return q.stop || !q.q.empty(); });
          if (q.q.empty()) return;
          f = std::move(q.q.front());
          q.q.pop_front();
          q.busy = 1;
        }
        f();
        { std::lock_guard lk(q.m); q.busy = 0; } q.cv.notify_all();
      }
    });
  }
  ~EmuBackend() { for (auto& q : qs) { { std::lock_guard lk(q.m); q.stop = true; } q.cv.notify_all(); q.th.join(); } }
  void delay() { int us; { std::lock_guard lk(rm); us = std::uniform_int_distribution<int>(0, max_us)(rng); } // Aktywne czekanie zamiast sleep_for: na Windows sleep_for(µs) śpi w praktyce ~1–15 ms.
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(us)) std::this_thread::yield(); }
  void enq(StreamV6 s, std::function<void()> f) { { std::lock_guard lk(qs[s].m); qs[s].q.push_back(std::move(f)); } qs[s].cv.notify_all(); }
  void gpu_stencil(StreamV6 s, int z0, int z1) { float* a = dcur; float* b = dnxt; enq(s, [=, this] { delay(); ref_range(a, b, n, r, z0, z1); }); }
  void copy_to_host(StreamV6 s, int z, float* h) { float* d = dnxt; size_t o = (size_t)z * L; enq(s, [=, this] { delay(); std::memcpy(h + o, d + o, L * 4); }); }
  void copy_to_device(StreamV6 s, int z, const float* h) { float* d = dnxt; size_t o = (size_t)z * L; enq(s, [=, this] { delay(); std::memcpy(d + o, h + o, L * 4); }); }
  void record(StreamV6 s, EvKindV6 k, int st) { { std::lock_guard lk(em); rec[k][st] = 1; } enq(s, [=, this] { { std::lock_guard lk(em); done[k][st] = 1; } ecv.notify_all(); }); }
  void stream_wait(StreamV6 s, EvKindV6 k, int st) {
    { std::lock_guard lk(em); if (!rec[k][st]) { ++bad_waits; return; } }
    enq(s, [=, this] { std::unique_lock lk(em); ecv.wait(lk, [&] { return (bool)done[k][st]; }); });
  }
  void host_wait(EvKindV6 k, int st) {
    std::unique_lock lk(em); if (!rec[k][st]) { ++bad_waits; return; }
    ecv.wait(lk, [&] { return (bool)done[k][st]; });
  }
  void flush(StreamV6) {}
  void swap_device() { std::swap(dcur, dnxt); }
  void sync_all() { for (auto& q : qs) { std::unique_lock lk(q.m); q.cv.wait(lk, [&] { return q.q.empty() && !q.busy; }); } }
  void range_push(const char*) { delay(); }   // losowe "zacięcie" CPU przed jego pracą
  void range_pop() {}
};

int main(int argc, char** argv) {
  const int seeds = argc > 1 ? std::atoi(argv[1]) : 3;
  const int max_us = argc > 2 ? std::atoi(argv[2]) : 300;
  std::mt19937 drng(11); std::uniform_real_distribution<float> D(0.f, 1.f);
  int fails = 0, total = 0, badw = 0;
  for (int n : {4, 6, 12, 33}) {
    std::vector<int> cls = {0, 1, 2, (n - 2) / 2, n - 4, n - 3, n - 2};
    for (int cl : cls) for (int steps : {1, 2, 3, 6}) for (int seed = 0; seed < seeds; ++seed) {
      const size_t N = (size_t)n * n * n;
      const HybridSplit sp = make_split(n, cl);
      Grid u(n), tmp(n);
      std::vector<float> da(N, 0.f), db(N, 0.f);   // "pamięć karty" – trwa między powtórzeniami, jak g_dev
      bool ok = true;
      for (int rep = 0; rep < 2; ++rep) {            // jak driver: kolejne powtórzenie na tych samych (brudnych) buforach
        std::vector<float> init(N, 0.f);
        for (int z = 1; z < n - 1; ++z) for (int y = 1; y < n - 1; ++y) for (int x = 1; x < n - 1; ++x)
          init[((size_t)z * n + y) * n + x] = D(drng);
        u.data = init;
        if (sp.uses_gpu()) std::memcpy(da.data(), u.ptr(), sp.upload_z1() * sp.layer_elems() * 4);
        HostTimesV6 ht;
        {
          EmuBackend be(n, 0.1f, steps, da.data(), db.data(), 1000u * seed + 17u * steps + cl + 7919u * rep, max_us);
          run_steps_v6(be, u, tmp, sp, steps, 0.1f, 3, ht);
          if (sp.uses_gpu())
            std::memcpy(u.ptr() + sp.offset(1), be.dcur + sp.offset(1), (sp.zc - 1) * sp.layer_elems() * 4);
          badw += be.bad_waits;
        }
        std::vector<float> ra = init, rb(N, 0.f);
        for (int s = 0; s < steps; ++s) { ref_range(ra.data(), rb.data(), n, 0.1f, 1, n - 1); std::swap(ra, rb); }
        if (std::memcmp(u.ptr(), ra.data(), N * 4)) ok = false;
      }
      ++total; if (!ok) { ++fails; if (fails <= 5) std::printf("BLAD: n=%d L=%d steps=%d seed=%d\n", n, cl, steps, seed); }
    }
  }
  std::printf("%d przypadkow, niezgodnych: %d, oczekiwan na niezapisane zdarzenie: %d -> %s\n", total, fails, badw,
              (fails || badw) ? "BLAD" : "WSZYSTKO IDENTYCZNE BIT W BIT");
  return (fails || badw) ? 1 : 0;
}
