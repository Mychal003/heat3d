# Stan projektu względem opisu (M1) i przeglądu literatury (M2)

Stan na 2026-12-03 (po v7). ✅ zrobione · 🟡 częściowo · ❌ brak.

## Implementacja (M3: „v0–v7 z profilowaniem”)
| obietnica | stan | gdzie |
|---|---|---|
| v0 sekwencyjna, wzorzec poprawności | ✅ | `src/v0_seq`, [iteracje/v0.md](iteracje/v0.md) |
| v1 OpenMP, właściwa kolejność pętli | ✅ (+ v1b – naprawa narzutu MSVC) | v1.md, v1b.md |
| v2 SIMD (AVX2) + blokowanie pod cache | ✅ jako v2a + v2b | v2a.md, v2b.md |
| v3 GPU naiwna | ✅ | v3.md |
| v4 pamięć współdzielona (M2) / blokowanie 2.5D (M1) | ✅ blokowanie 2.5D – zmiana planu M2 uzasadniona profilem v3 | v4.md |
| v5 hybryda, plastry wzdłuż z, halo przez pamięć pinned | ✅ | v5.md |
| v6 nakładanie wymiany na obliczenia (najpierw brzegi, potem wnętrze, strumienie) | ✅ | v6.md |
| v7 automatyczny dobór proporcji CPU/GPU | ✅ (temporal blocking – nie, M1 dawał wybór) | v7.md |
| własny rdzeń obliczeń, bez gotowych bibliotek | ✅ (OpenMP, CUDA Runtime) | – |
| weryfikacja: rozwiązanie analityczne + v0 | ✅ każda wersja; test zbieżności ok. dx² (v0) | v0.md 3 |
| kryterium końca: zbliżenie do zmierzonego sufitu pamięci | ✅ CPU 91% (v2b), GPU 86% (v4) | [podsumowanie.md](podsumowanie.md) |
| profilowanie GPU: Nsight Compute, Nsight Systems | ✅ v3, v4 (ncu); v5, v6 (nsys + zrzuty) | v3.md 5, v4.md 5, v5.md 5, v6.md 5 |
| profilowanie CPU: perf / LIKWID (M1) | 🟡 perf/LIKWID nie działają na Windows; są raporty wektoryzacji MSVC i STREAM, brak profilu z profilera (VTune na I5-13500H – TODO; na R5-5600X: AMD uProf) | v0.md 5, v1.md 5 |

## Badania (M4) – plan z M1 i M2
| badanie | stan | uwagi |
|---|---|---|
| czas i przepustowość w funkcji N (od cache do limitu pamięci GPU) | 🟡 v0 (64–512), v3/v4 (128–768) | brak N = 1024 (obiecane w M1/M2) – sprawdzić pamięć: host 16 GB, `--check-ref` przy 1024 nie zmieści się |
| silne skalowanie CPU (przyspieszenie, efektywność, Amdahl) | 🟡 dane są (v1–v2b, 1–12 wątków, 2 komputery) | brak opracowania: efektywność, komentarz do Amdahla (program ograniczony pamięcią – właściwy model: roofline) |
| porównanie CPU / GPU / hybryda | ✅ | podsumowanie.md |
| wpływ proporcji podziału CPU/GPU | ✅ | v5.md 4.1, v6.md 4.3, v7.md |
| skalowanie słabe | ❌ | np. stały rozmiar na wątek / na urządzenie |
| zużycie zasobów: pamięć, PCIe, roofline | 🟡 PCIe zmierzone (11,8 GB/s zwykła, ok. 18–25 GB/s pinned), sufity zmierzone | brak wykresu roofline |
| metodologia: rozgrzewka, powtórzenia, mediana | ✅ | – |
| przedziały ufności | ❌ | program zapisuje tylko medianę i minimum; `compare_versions.py` ma rundy – można policzyć |
| analiza teoretyczna: RAM, PRAM CREW, komunikacja Θ(N²) vs Θ(N³) | ❌ | rozdział w raporcie końcowym |
| v7: różne rozmiary siatki, wpływ zapasu | ❌ (TODO) | v7.md 4.4, 4.5 |

## Otwarte drobne sprawy
- v0.md – potwierdzenie testu zbieżności i profil VTune; v1.md – liczby z profilu v0, potwierdzenie „bit w bit”.
- Pliki .tex (M1, M2), poza repozytorium: autorzy „Imię Nazwisko 1/2”; M1 dołącza `analiza_ryzyka.tex`, którego nie ma.
- Bibliografia raportu końcowego: Micikevicius (blokowanie 2.5D – użyte w v4, było w literaturze M1, brak w M2);
  Williams i in. (roofline) – jeśli w raporcie będzie wykres roofline.
- Numery slajdów Mattsona [3] w v1 poprawione na zgodne z PDF i M2 (42/46, 56, 16).
- Tagi w git: w repozytorium nie ma tagów v0–v7, do których odwołują się notatki – do dodania i wysłania (`git push --tags`).
- Dwa komputery: M2 wymienia tylko Ryzen 5 5600X; ścieżka v0–v2b była najpierw mierzona na I5-13500H (laptop), potem
  powtórzona na R5-5600X. W raporcie opisać obie platformy.
