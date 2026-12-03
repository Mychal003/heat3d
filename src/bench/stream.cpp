// Pomiar przepustowości pamięci RAM w stylu benchmarku STREAM (McCalpin).
// Cztery proste operacje na trzech dużych tablicach (copy, scale, add, triad), wynik w GB/s.
// Służy jako sufit, z którym porównujemy wersje CPU. Bajty liczymy jak w STREAM:
// copy i scale to 8 B na element, add i triad 12 B.
// Użycie: bench_stream [--mb 256] [--reps 10] [--threads T] [--machine NAZWA] [--csv PLIK]

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "timer.hpp"

int main(int argc, char** argv) {
    int mb = 256;  // rozmiar JEDNEJ tablicy w MB (musi być >> L3, tu 18-32 MB)
    int reps = 10;
    int threads = 0;
    std::string machine, csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mb") && i + 1 < argc) mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--machine") && i + 1 < argc) machine = argv[++i];
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else { std::fprintf(stderr, "Nieznana opcja: %s\n", argv[i]); return 1; }
    }
    if (machine.empty()) {
        const char* m = std::getenv("COMPUTERNAME");
        if (!m) m = std::getenv("HOSTNAME");
        machine = m ? m : "unknown";
    }
    if (threads > 0) omp_set_num_threads(threads);
    const int nthreads = omp_get_max_threads();

    const int n = static_cast<int>(static_cast<long long>(mb) * 1024 * 1024 / sizeof(float));
    std::vector<float> va(n), vb(n), vc(n);
    float* a = va.data();
    float* b = vb.data();
    float* c = vc.data();
    const float s = 3.0f;

    // Inicjalizacja równoległa, tym samym podziałem co pomiary.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) { a[i] = 1.0f; b[i] = 2.0f; c[i] = 0.0f; }

    const char* names[4] = {"copy", "scale", "add", "triad"};
    const double bytes[4] = {8.0 * n, 8.0 * n, 12.0 * n, 12.0 * n};
    double best[4] = {1e30, 1e30, 1e30, 1e30};

    for (int r = 0; r < reps; ++r) {
        double t[4];
        Timer tm;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) c[i] = a[i];
        t[0] = tm.seconds(); tm.reset();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) b[i] = s * c[i];
        t[1] = tm.seconds(); tm.reset();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
        t[2] = tm.seconds(); tm.reset();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) a[i] = b[i] + s * c[i];
        t[3] = tm.seconds();
        if (r > 0)  // pierwsze powtórzenie = rozgrzewka
            for (int k = 0; k < 4; ++k) best[k] = std::min(best[k], t[k]);
    }

    std::printf("=== STREAM (%s) ===\n", machine.c_str());
    std::printf("tablica: %d MB x 3, watki: %d, powtorzen: %d (najlepszy wynik)\n", mb, nthreads, reps);
    double gbs[4];
    for (int k = 0; k < 4; ++k) {
        gbs[k] = bytes[k] / best[k] / 1e9;
        std::printf("  %-6s %8.2f GB/s\n", names[k], gbs[k]);
    }
    // zabezpieczenie, żeby kompilator nie wyrzucił obliczeń
    std::printf("(kontrola: %.1f)\n", static_cast<double>(a[n / 2]));

    if (!csv.empty()) {
        std::ifstream test(csv);
        bool header = !test.good();
        test.close();
        std::ofstream f(csv, std::ios::app);
        if (header) f << "machine,threads,mb,copy_gbs,scale_gbs,add_gbs,triad_gbs\n";
        f << machine << ',' << nthreads << ',' << mb << ',' << gbs[0] << ',' << gbs[1] << ','
          << gbs[2] << ',' << gbs[3] << '\n';
    }
    return 0;
}
