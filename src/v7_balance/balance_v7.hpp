#pragma once
// Automatyczny dobór podziału CPU/GPU w trakcie obliczeń (v7). Plik bez CUDA, testowany emulatorem
// (tests/test_v7_balance.cpp).
//
// Obliczenia idą segmentami po kilka-kilkadziesiąt kroków; każdy segment to protokół v6 ze stałym podziałem.
// Po segmencie wszystko jest zsynchronizowane, więc można przesunąć granicę i przenieść warstwy, które
// zmieniają właściciela (między RAM a kartą).
//
// Podział wybieramy z pomiarów: g to czas jednej warstwy na GPU, c na CPU. Szukamy liczby warstw CPU L,
// przy której CPU kończy o margin wcześniej niż karta: L = a*N / (c + a), gdzie a = (1 - margin) * g.
// Zapas zamiast równowagi, bo w v6 karta zaczynała czekać, gdy CPU dostało choćby 2 warstwy za dużo.
// Żeby szum pomiarów nie przestawiał podziału, g i c są uśredniane od ostatniej zmiany, a histereza jest
// szersza w stronę mniejszej pracy CPU niż większej (szczegóły i testy: docs/iteracje/v7.md, sekcja 2).
// Gdy podział stoi, segmenty się wydłużają.

#include <algorithm>
#include <cmath>
#include <vector>

#include "grid.hpp"
#include "hybrid_split.hpp"
#include "overlap_v6.hpp"

struct BalanceParamsV7 {
    double margin = 0.07;      // CPU ma kończyć ~7% wcześniej niż GPU (v6: optimum, gdy CPU czeka ~7% kroku)
    double hysteresis = 0.03;  // pas bez zmian w stronę „CPU za mało pracy”: 1 warstwa + 3% L*
    int seg_min = 10;          // najkrótszy segment [kroki]
    int seg_max = 80;          // najdłuższy segment
};

// Pomiar jednego segmentu (czasy na krok, w sekundach).
struct SegmentStatsV7 {
    int start_step = 0;
    int steps = 0;
    int cpu_layers = 0;
    int gpu_layers = 0;
    double gpu_s = 0.0;   // kernele GPU na krok
    double cpu_s = 0.0;   // praca CPU na krok
    double wait_s = 0.0;  // czekanie CPU na krok
    double wall_s = 0.0;  // cały segment / liczba kroków (z synchronizacją i ewentualnym przeniesieniem warstw)
};

// Docelowa liczba warstw CPU (ciągła) z pomiarów segmentu.
inline double balance_target_v7(const SegmentStatsV7& st, int n, double margin) {
    if (st.cpu_layers <= 0 || st.gpu_layers <= 0 || st.gpu_s <= 0.0 || st.cpu_s <= 0.0) return st.cpu_layers;
    const double N = n - 2;
    const double g = st.gpu_s / st.gpu_layers;
    const double c = st.cpu_s / st.cpu_layers;
    const double a = (1.0 - margin) * g;
    return a * N / (c + a);
}

// Polityka v7 (z pamięcią: średnie od ostatniej zmiany podziału). Wywoływana po każdym segmencie.
class BalancerV7 {
public:
    int operator()(const SegmentStatsV7& st, int n, const BalanceParamsV7& bp) {
        const int L = st.cpu_layers;
        if (L <= 0 || st.gpu_layers <= 0 || st.gpu_s <= 0.0 || st.cpu_s <= 0.0) return L;
        if (L != last_L_) {  // podział się zmienił – średnie od nowa
            sum_g_ = sum_c_ = 0.0;
            count_ = 0;
            last_L_ = L;
        }
        sum_g_ += st.gpu_s / st.gpu_layers;
        sum_c_ += st.cpu_s / st.cpu_layers;
        ++count_;
        SegmentStatsV7 avg = st;  // średnie czasy na warstwę × liczba warstw
        avg.gpu_s = sum_g_ / count_ * st.gpu_layers;
        avg.cpu_s = sum_c_ / count_ * st.cpu_layers;
        target_ = balance_target_v7(avg, n, bp.margin);
        const bool overloaded = L > target_ + 0.5;                              // CPU za dużo pracy
        const bool underused = L < target_ - (1.0 + bp.hysteresis * target_);   // CPU wyraźnie za mało
        if (!overloaded && !underused) return L;
        // Po zmianie podziału średnia opiera się na jednym segmencie – wtedy reagujemy tylko na duże
        // odchylenie (start daleko od celu); małe czeka na drugi pomiar, żeby szum nie przesuwał granicy.
        const bool far = std::fabs(target_ - L) > 2.0 + 0.1 * target_;
        if (count_ < 2 && !far) return L;
        int next = static_cast<int>(std::lround(target_));
        // Blisko celu, w stronę krawędzi (więcej pracy dla CPU): tylko połowa różnicy – przestrzelenie kosztuje
        // dużo (karta czeka). Od krawędzi (CPU przeciążone) i z daleka – od razu do celu.
        if (underused && !far) next = L + (next - L + 1) / 2;
        return std::clamp(next, 1, std::max(1, n - 3));
    }
    double last_target() const { return target_; }

private:
    int last_L_ = -1;
    double sum_g_ = 0.0, sum_c_ = 0.0;
    int count_ = 0;
    double target_ = 0.0;
};

// Przeniesienie warstw przy zmianie podziału z L_old na L_new warstw CPU (wszystko zsynchronizowane).
template <class Backend>
void migrate_v7(Backend& be, Grid& u, int n, int L_old, int L_new) {
    const HybridSplit a = make_split(n, L_old);
    const HybridSplit b = make_split(n, L_new);
    if (b.zc < a.zc)        // CPU przejmuje warstwy [b.zc, a.zc); potrzebuje też nowej warstwy brzegowej GPU b.zc−1
        be.layers_to_host(b.zc - 1, a.zc, u.ptr());
    else if (b.zc > a.zc)   // GPU przejmuje warstwy [a.zc, b.zc); potrzebuje też nowej warstwy brzegowej CPU b.zc
        be.layers_to_device(a.zc, b.zc + 1, u.ptr());
}

// Obliczenia z automatycznym doborem podziału. `policy(stats, n, bp)` zwraca nową liczbę warstw CPU
// (w heat_v7: BalancerV7; test podstawia losową, żeby sprawdzić przenoszenie warstw w obie strony).
// Backend: jak w overlap_v6.hpp oraz layers_to_host, layers_to_device, on_split_change(split, u, tmp),
// gpu_time_sum(k) – suma czasów kerneli GPU z ostatnich k kroków [s].
template <class Backend, class Policy>
void run_balanced_v7(Backend& be, Grid& u, Grid& tmp, int n, int cpu_layers0, int steps, float r, int block,
                     const BalanceParamsV7& bp, Policy policy, std::vector<SegmentStatsV7>& log) {
    int L = std::clamp(cpu_layers0, 1, std::max(1, n - 3));
    int seg = bp.seg_min;
    int unchanged = 0;
    int done = 0;
    be.on_split_change(make_split(n, L), u, tmp);
    while (done < steps) {
        const int k = std::min(seg, steps - done);
        const HybridSplit sp = make_split(n, L);
        HostTimesV6 ht;
        Timer tw;
        run_steps_v6(be, u, tmp, sp, k, r, block, ht);  // kończy się synchronizacją wszystkiego

        SegmentStatsV7 st;
        st.start_step = done;
        st.steps = k;
        st.cpu_layers = sp.cpu_layers();
        st.gpu_layers = sp.gpu_layers();
        st.gpu_s = be.gpu_time_sum(k) / k;
        st.cpu_s = ht.cpu_s / k;
        st.wait_s = ht.wait_s / k;
        done += k;

        if (done < steps) {
            const int L_new = std::clamp(policy(st, n, bp), 1, std::max(1, n - 3));
            if (L_new != L) {
                migrate_v7(be, u, n, L, L_new);
                be.on_split_change(make_split(n, L_new), u, tmp);
                L = L_new;
                seg = bp.seg_min;
                unchanged = 0;
            } else if (++unchanged >= 2) {
                seg = std::min(seg * 2, bp.seg_max);
            }
        }
        st.wall_s = tw.seconds() / k;
        log.push_back(st);
    }
}
