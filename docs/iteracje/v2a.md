# v2a – OpenMP + wektoryzacja (SIMD)

**Autor:** Natalia Polańska  
**Commit / tag:** `v2a`  
**Komputer:** YOGA-Natalcia (i5-13500H), tryb „Wydajność”, ładowarka

## 1. Punkt wyjścia
[v1b.md](v1b.md), sekcja 6: przy małej liczbie wątków ogranicza sama szybkość obliczeń,
a najgłębsza pętla nie jest zwektoryzowana (MSVC, kod 1200: kompilator nie może wykluczyć,
że tablice odczytu i zapisu nachodzą na siebie).

## 2. Zmiana
1. Wskaźniki na początki 5 wierszy wejściowych (środkowy, y±1, z±1) i wiersza wyniku,
   oznaczone `__restrict` – zapewnienie, że się nie nakładają (to prawda: `u` i `un` to osobne tablice).
2. Najgłębsza pętla z prostym indeksem `x` zamiast liczenia `i = (z·n + y)·n + x`.
3. Dyrektywa `#pragma loop(ivdep)` (MSVC) / `#pragma GCC ivdep` (GCC): iteracje są niezależne.

Dwa warianty tego samego kodu:
- `heat_v2a` – domyślne instrukcje wektorowe MSVC (SSE2: 4 floaty naraz),
- `heat_v2a_avx2` – `/arch:AVX2` (8 floatów naraz).

Wynik się nie zmienia: wektor liczy kilka niezależnych punktów naraz, każdy tym samym wzorem
i w tej samej kolejności działań.

## 3. Poprawność
`heat_v2a --check-ref`, `heat_v2a_avx2 --check-ref` → identyczne bit w bit z v0.

## 4. Diagnostyka – raport wektoryzacji (`vec_report_v2a.txt`)
Dla najgłębszej pętli (linia 57) w obu wariantach: **`info C5001: pętla wektoryzowana`**.
Kod 1200 zniknął – zapewnienie `__restrict` + `ivdep` wystarczyło. Pętle zewnętrzne: 1106
(normalne – wektoryzowana jest tylko najgłębsza).

Uwaga (Linux/GCC): GCC przy -O3 wektoryzuje nawet pętlę v0/v1b – sam dodaje sprawdzenie
nakładania się tablic w trakcie działania. MSVC tego nie robi, stąd na Windows kod 1200.
To wyjaśnia, dlaczego v0 na Linuksie (GCC) było ~2× szybsze niż na Windows (MSVC).

## 5. Pomiary
Dane: `results/v2a_YOGA-NATALCIA.csv`, `results/v2a_avx2_YOGA-NATALCIA.csv`.

### 5.1 Jeden wątek (rdzeń P, `--affinity 1`), n = 512, 50 kroków

| wersja | czas [s] | MLUPS | GB/s ef. | vs v1b |
|---|---|---|---|---|
| v1b (skalarnie) | 7,89 | 841 | 6,7 | 1,00 |
| v2a (SSE2, 4 floaty) | 3,90 | 1700 | 13,6 | **2,02×** |
| v2a_avx2 (AVX2, 8 floatów) | 3,65 | 1816 | 14,5 | **2,16×** |

- Wektoryzacja przyspieszyła jeden rdzeń ponad 2×.
- AVX2 (8 floatów naraz) daje tylko +7% względem SSE2 (4 floaty), choć teoretycznie mogłoby 2×.
  Powód: jeden rdzeń osiąga już 14,5 GB/s przy 17,9 GB/s dostępnych z jednego rdzenia
  (STREAM copy, [v1.md](v1.md) sekcja 5.2) – czyli ~81% swojej przepustowości pamięci.
  Obliczenia przestały być wąskim gardłem nawet dla jednego wątku.

### 5.2 Wiele wątków (100 kroków), MLUPS

| n | v1b 4 w. | v2a_avx2 4 w. | v1b 12 w. | v2a_avx2 12 w. |
|---|---|---|---|---|
| 128 | 2150* | **7210** | 4775 | **7621** |
| 256 | 2748 | 2999* | 3959 | 3754 |
| 384 | 3193 | 3530 | 3476 | 3461 |
| 512 | 3104 | **3831** | 3092 | **3119** |

\* duży rozrzut pomiarów (mediana vs minimum > 10%).

- **n = 128 (16 MB, mieści się w L3):** wektoryzacja daje 1,6–3,4× – gdy dane są w cache,
  szybsze liczenie od razu się opłaca.
- **n = 512, 4 wątki:** +23% (3104 → 3831 MLUPS).
- **n = 512, 12 wątków: bez zmian** (3092 → 3119). 12 wątków jest wolniejsze niż 4.

## 6. Wnioski i decyzja
- Wektoryzacja usunęła ograniczenie obliczeniowe: teraz **wszędzie ogranicza pamięć**.
- Porównanie z „sufitem” (STREAM copy, ta sama konwencja 8 B na punkt):

  | konfiguracja (n = 512) | GB/s ef. | STREAM copy | % sufitu |
  |---|---|---|---|
  | v2a_avx2, 4 wątki | 30,6 | 43,6 | **70%** |
  | v2a_avx2, 12 wątków | 25,0 | 43,7 | **57%** |

  Gdyby stencil czytał każdy punkt z RAM dokładnie raz (jak STREAM copy), limit wynosiłby
  ~43,6 GB/s ÷ 8 B ≈ **5400 MLUPS**. Brakujące 30–43% to ponowne czytanie warstw z−1 i z+1,
  które nie zmieściły się w cache – im więcej wątków, tym gorzej (okno ~3 MB na wątek).
- **Decyzja → v2b: blokowanie pod cache w osi y**, żeby okno każdego wątku mieściło się w L2
  (np. 96 KB dla bloku 16 wierszy) i każdy punkt był czytany z RAM raz na krok.
  Kolejne wersje budujemy na wariancie AVX2 (najszybszy).

## 7. Powtórzenie na komputerze do hybrydy (MICHAL_PC: Ryzen 5 5600X)
`python scripts/run_series.py v2a --sizes 512 --steps 100 --threads 1 2 3 4 6 12` i to samo dla `v2a_avx2`
(`results/v2a_MICHAL_PC.csv`, `results/v2a_avx2_MICHAL_PC.csv`). MLUPS:

| wątki | v1b | v2a (SSE2) | v2a_avx2 | v2a / v1b | GB/s ef. (v2a) | % STREAM |
|---|---|---|---|---|---|---|
| 1 | 1 081 | 2 197 | **2 422** | 2,03× | 17,6 | 72% |
| 2 | 2 048 | **2 769** | 2 756 | 1,35× | 22,1 | **90%** |
| 3 | 2 526 | 2 702 | 2 702 | 1,07× | 21,6 | 88% |
| 4 | 2 518 | 2 553 | 2 510 | 1,01× | 20,4 | 83% |
| 6 | 2 005 | 2 043 | 2 037 | 1,02× | 16,3 | 67% |
| 12 | 1 446 | 1 460 | 1 464 | 1,01× | 11,7 | 48% |

- **Wektoryzacja podwaja wydajność jednego wątku** (2 197 wobec 1 081 MLUPS) – jak na laptopie (1 700 wobec 770–840).
- **AVX2 pomaga tylko na 1 wątku** (+10%); od 2 wątków v2a i v2a_avx2 są równe – program jest już ograniczony
  pamięcią, a szersze instrukcje nie przyspieszą pamięci (laptop: to samo).
- **Na Ryzenie v2a już przy 2 wątkach osiąga 90% STREAM** (2,60× względem v0). Dla porównania v2b na Ryzenie
  ([v2b.md](v2b.md) 6.2): 2 796 MLUPS, czyli **blokowanie dodaje tu tylko ~1%**, a na laptopie +15%
  (v2a_avx2 3 831 → v2b 4 400 MLUPS przy 4 wątkach). Hipoteza: v2b poprawia ponowne użycie warstw z−1, z, z+1
  w cache; przy n = 512 okno 3 warstw to ~3 MB na wątek. Na Ryzenie optimum to 2 wątki (~6 MB) przy 32 MB L3 –
  okno mieści się w cache i bez blokowania. Na laptopie optimum to 4 wątki (~12 MB) przy 18 MB L3 współdzielonego
  z innym ruchem – bez blokowania część warstw wypada z cache. Do sprawdzenia profilerem (AMD uProf / VTune).
