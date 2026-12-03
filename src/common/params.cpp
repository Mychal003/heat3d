#include "params.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

void print_usage(const char* prog) {
    std::printf(
        "Uzycie: %s [opcje]\n"
        "  --n N          punktow na krawedz siatki (domyslnie 128)\n"
        "  --steps S      liczba krokow czasu (domyslnie 100)\n"
        "  --r R          r = alpha*dt/dx^2, <= 1/6 (domyslnie 0.1)\n"
        "  --reps K       liczba mierzonych powtorzen (domyslnie 3)\n"
        "  --warmup W     powtorzenia na rozgrzewke (domyslnie 1)\n"
        "  --threads T    liczba watkow CPU (0 = domyslna)\n"
        "  --no-verify    pomin sprawdzanie poprawnosci\n"
        "  --check-ref    porownaj wynik z wersja wzorcowa v0 (punkt po punkcie)\n"
        "  --block B      [v2b] wysokosc bloku w osi y\n"
        "  --zchunk Z     [v4] dlugosc odcinka osi z na blok watkow GPU\n"
        "  --cpu-layers L [v5] ile warstw z liczy CPU w hybrydzie (0 = wszystko GPU); w v7: podzial poczatkowy\n"
        "  --margin M     [v7] zapas CPU przy automatycznym doborze podzialu (np. 0.07)\n"
        "  --csv PLIK     dopisz wynik do pliku CSV\n"
        "  --machine NAZWA etykieta komputera w CSV\n",
        prog);
}

static const char* need_value(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "Brak wartosci dla %s\n", argv[i]);
        std::exit(1);
    }
    return argv[++i];
}

Params parse_args(int argc, char** argv) {
    Params p;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if      (!std::strcmp(a, "--n"))         p.n = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--steps"))     p.steps = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--r"))         p.r = static_cast<float>(std::atof(need_value(i, argc, argv)));
        else if (!std::strcmp(a, "--reps"))      p.reps = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--warmup"))    p.warmup = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--threads"))   p.threads = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--no-verify")) p.verify = false;
        else if (!std::strcmp(a, "--check-ref")) p.check_ref = true;
        else if (!std::strcmp(a, "--block"))     p.block = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--zchunk"))    p.zchunk = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--cpu-layers")) p.cpu_layers = std::atoi(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--margin"))    p.margin = std::atof(need_value(i, argc, argv));
        else if (!std::strcmp(a, "--csv"))       p.csv = need_value(i, argc, argv);
        else if (!std::strcmp(a, "--machine"))   p.machine = need_value(i, argc, argv);
        else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) { print_usage(argv[0]); std::exit(0); }
        else {
            std::fprintf(stderr, "Nieznana opcja: %s\n", a);
            print_usage(argv[0]);
            std::exit(1);
        }
    }

    if (p.machine.empty()) {
        // Windows ustawia COMPUTERNAME, Linux zwykle HOSTNAME.
        const char* m = std::getenv("COMPUTERNAME");
        if (!m) m = std::getenv("HOSTNAME");
        p.machine = m ? m : "unknown";
    }

    if (p.n < 3)     { std::fprintf(stderr, "--n musi byc >= 3\n"); std::exit(1); }
    if (p.steps < 1) { std::fprintf(stderr, "--steps musi byc >= 1\n"); std::exit(1); }
    if (p.reps < 1)  { std::fprintf(stderr, "--reps musi byc >= 1\n"); std::exit(1); }
    return p;
}
