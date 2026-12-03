#include "driver.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "problem.hpp"
#include "reference.hpp"
#include "timer.hpp"

namespace {

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

bool file_exists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

}  // namespace

int run_main(const char* version, int argc, char** argv, SimFn sim) {
    Params p = parse_args(argc, argv);

    // --- Warunek stabilności schematu jawnego: r <= 1/6 (Langtangen [1]) ---
    if (p.r > 1.0f / 6.0f) {
        std::fprintf(stderr, "BLAD: r = %.4f > 1/6 – schemat jawny bedzie niestabilny.\n", p.r);
        return 1;
    }

    const int n = p.n;
    const double interior = static_cast<double>(n - 2) * (n - 2) * (n - 2);  // punkty liczone
    const double mem_mb = 2.0 * static_cast<double>(n) * n * n * sizeof(float) / (1024.0 * 1024.0);

    std::printf("=== heat3d %s ===\n", version);
    std::printf("komputer: %s\n", p.machine.c_str());
    std::printf("siatka: %d^3 (%.0f punktow wewnetrznych), krokow: %d, r = %.4f\n",
                n, interior, p.steps, p.r);
    std::printf("pamiec na dwie tablice: %.1f MB\n", mem_mb);
    std::printf("powtorzenia: %d (+%d rozgrzewka)\n\n", p.reps, p.warmup);

    Grid u(n), tmp(n);  // obie tablice startują wyzerowane, więc brzegi = 0

    std::vector<double> times, transfers, computes;
    SimResult last;
    for (int rep = 0; rep < p.warmup + p.reps; ++rep) {
        init_sine(u);  // każde powtórzenie startuje od tego samego stanu
        Timer t;
        last = sim(u, tmp, p);
        double wall = t.seconds();

        bool measured = rep >= p.warmup;
        std::printf("%s %d: %.4f s", measured ? "pomiar   " : "rozgrzewka", rep, wall);
        if (last.transfer_s > 0) std::printf(" (w tym transfery %.4f s)", last.transfer_s);
        std::printf("\n");
        if (measured) {
            times.push_back(wall);
            transfers.push_back(last.transfer_s);
            computes.push_back(last.compute_s);
        }
    }

    const double t_med = median(times);
    const double t_min = *std::min_element(times.begin(), times.end());
    const double updates = interior * p.steps;
    // MLUPS = miliony aktualizacji punktów na sekundę – miara niezależna od rozmiaru siatki.
    const double mlups = updates / t_med / 1e6;
    // Efektywna przepustowość: minimalny ruch to 4 B odczytu + 4 B zapisu na punkt na krok.
    // (Rzeczywisty ruch jest większy – patrz docs/iteracje/v0.md – ale ta miara
    //  pozwala porównać wersje między sobą i z maksymalną przepustowością sprzętu.)
    const double gbs = updates * 8.0 / t_med / 1e9;

    std::printf("\nczas (mediana): %.4f s, min: %.4f s\n", t_med, t_min);
    std::printf("czas na krok:   %.3f ms\n", t_med / p.steps * 1e3);
    std::printf("wydajnosc:      %.1f MLUPS\n", mlups);
    std::printf("przepustowosc:  %.2f GB/s (efektywna, 8 B/punkt)\n", gbs);
    if (last.threads > 0)
        std::printf("watki CPU:      %d\n", last.threads);
    else
        std::printf("liczy:          GPU\n");

    // [od v3] Wersje GPU: osobno czas samych obliczeń (bez przesyłania danych CPU<->GPU).
    const double tr_med = median(transfers);
    if (tr_med > 0) {
        const double c_med = median(computes);
        std::printf("\nw tym transfery CPU<->GPU: %.4f s (%.0f%% czasu)\n", tr_med, 100.0 * tr_med / t_med);
        std::printf("same obliczenia:           %.4f s -> %.1f MLUPS, %.2f GB/s (efektywna)\n", c_med,
                    updates / c_med / 1e6, updates * 8.0 / c_med / 1e9);
    }

    // --- Sprawdzenie poprawności ---
    double err_disc = -1, err_cont = -1;
    if (p.verify) {
        ErrorStats ed = compare_to_mode(u, amplitude_discrete(n, p.r, p.steps));
        ErrorStats ec = compare_to_mode(u, amplitude_continuous(n, p.r, p.steps));
        err_disc = ed.rel_l2;
        err_cont = ec.rel_l2;
        std::printf("\nPOPRAWNOSC\n");
        std::printf("  vs rozw. dyskretne (tylko zaokraglenia float): rel L2 = %.3e, max = %.3e\n",
                    ed.rel_l2, ed.max_abs);
        std::printf("  vs rozw. analityczne (blad metody ~dx^2):      rel L2 = %.3e, max = %.3e\n",
                    ec.rel_l2, ec.max_abs);
        // Próg: błąd zaokrągleń rośnie z liczbą kroków; 1e-3 to bardzo bezpieczny zapas,
        // a błąd w kodzie (np. zły sąsiad) daje błędy rzędu 1e-1 i więcej.
        bool ok = ed.rel_l2 < 1e-3;
        std::printf("  WYNIK: %s\n", ok ? "OK" : "BLAD – wynik nie zgadza sie ze schematem!");
        if (!ok) return 2;
    }

    // --- [od v1] Porównanie z wersją wzorcową (v0), punkt po punkcie ---
    if (p.check_ref) {
        Grid ru(n), rtmp(n);
        init_sine(ru);
        reference_simulate(ru, rtmp, p.steps, p.r);
        ErrorStats er = compare_grids(u, ru);
        std::printf("\nPOROWNANIE Z v0 (wzorzec)\n");
        std::printf("  max |roznica| = %.3e, rel L2 = %.3e\n", er.max_abs, er.rel_l2);
        if (er.max_abs == 0.0)
            std::printf("  WYNIK: identyczny bit w bit z v0\n");
        else
            std::printf("  WYNIK: %s\n", er.rel_l2 < 1e-5 ? "OK (roznice na poziomie zaokraglen float)"
                                                         : "BLAD – wynik rozni sie od v0!");
        if (er.rel_l2 >= 1e-5) return 3;
    }

    // --- CSV ---
    if (!p.csv.empty()) {
        bool header = !file_exists(p.csv);
        std::ofstream f(p.csv, std::ios::app);
        if (!f) {
            std::fprintf(stderr, "Nie moge otworzyc %s\n", p.csv.c_str());
            return 1;
        }
        if (header)
            f << "version,machine,n,steps,r,threads,reps,time_median_s,time_min_s,"
                 "transfer_median_s,ms_per_step,mlups,gbs_effective,mem_mb,"
                 "err_discrete_rel_l2,err_analytic_rel_l2\n";
        // [od v2b] parametr bloku dopisywany do etykiety wersji, np. v2b[by=16]
        std::string label = version;
        if (p.block > 0) label += "[by=" + std::to_string(p.block) + "]";
        // [od v4] długość odcinka osi z, np. v4[bz=64]
        if (p.zchunk > 0) label += "[bz=" + std::to_string(p.zchunk) + "]";
        // [od v5] liczba warstw CPU w hybrydzie, np. v5[cpu=36]
        if (p.cpu_layers >= 0) label += "[cpu=" + std::to_string(p.cpu_layers) + "]";
        // [od v7] zapas CPU przy doborze podziału, np. v7[m=0.07]
        if (p.margin >= 0.0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "[m=%g]", p.margin);
            label += buf;
        }
        f << label << ',' << p.machine << ',' << n << ',' << p.steps << ',' << p.r << ','
          << last.threads << ',' << p.reps << ',' << t_med << ',' << t_min << ','
          << median(transfers) << ',' << t_med / p.steps * 1e3 << ',' << mlups << ',' << gbs
          << ',' << mem_mb << ',' << err_disc << ',' << err_cont << '\n';
        std::printf("\nzapisano do %s\n", p.csv.c_str());
    }
    return 0;
}
