# v1b – OpenMP z lokalnymi kopiami parametrów pętli

**Autor:** Natalia Polańska  
**Commit / tag:** `v1b`  
**Komputer:** YOGA-Natalcia (i5-13500H), tryb „Wydajność”, ładowarka

## 1. Punkt wyjścia
[v1.md](v1.md), sekcja 5.1: MSVC zgłasza dla pętli w v1 kod 501 (parametry pętli czytane z pamięci
w każdej iteracji, bo w regionie OpenMP są przekazywane przez wskaźnik). Skutek: v1 na 1 wątku
jest ~1,8× wolniejsze od v0.

## 2. Zmiana
`#pragma omp parallel for` rozbite na `#pragma omp parallel` + `#pragma omp for`.
W regionie równoległym każdy wątek tworzy lokalne kopie `n`, `r`, kroków `sy`, `sz`
i wskaźników tablic. Nic innego się nie zmienia (ten sam podział pracy, brak wektoryzacji).

## 3. Poprawność
`heat_v1b --n 128 --steps 50 --check-ref` → identyczny bit w bit z v0.

## 4. Pomiary
Konfiguracja jak w v1 (tryb „Wydajność”, ładowarka, przeglądarka zamknięta, mediana z 3).
Dane: `results/v1b_YOGA-NATALCIA.csv`. Wzorzec: v0 na rdzeniu P, n = 512: 8,27 s, 802 MLUPS.

### 4.1 Skalowanie, n = 512, 50 kroków

| wątki | v1 [s] | v1b [s] | v1b MLUPS | v1b GB/s ef. | S vs v0 |
|---|---|---|---|---|---|
| 1 (rdzeń P, `--affinity 1`) | 14,54 | **7,89** | 841 | 6,7 | 1,05 |
| 2 | 6,88 | **4,20** | 1579 | 12,6 | 1,97 |
| 4 | 3,37 | **2,36** | 2815 | 22,5 | 3,51 |
| 8 | 3,29 | **2,29** | 2896 | 23,2 | 3,61 |
| 12 | 2,42 | **2,15** | 3090 | 24,7 | 3,85 |
| 16 | 2,37 | **2,36** | 2808 | 22,5 | 3,50 |

- **Hipoteza z v1 potwierdzona:** v1b na 1 wątku (841 MLUPS) ≈ v0 (802 MLUPS); względem v1 to
  **1,84×** na każdy wątek.
- **Ale najlepszy czas całego procesora poprawił się tylko o ~10%** (2,37 s → 2,15 s): od 4 wątków
  wydajność prawie przestaje rosnąć (~2800–3100 MLUPS), a 16 wątków jest wolniejsze niż 12.

### 4.2 Wpływ rozmiaru siatki (100 kroków)

| n | pamięć (2 tablice) | 4 wątki MLUPS | 12 wątków MLUPS |
|---|---|---|---|
| 128 | 16 MB | 2150* | **4775** |
| 256 | 128 MB | 2748 | 3959 |
| 384 | 432 MB | 3193 | 3476 |
| 512 | 1024 MB | 3104 | **3092** |

\* n = 128 przy 4 wątkach: duży rozrzut (mediana 0,093 s vs min 0,070 s) – krok trwa < 1 ms,
więc narzut uruchamiania wątków w każdym kroku jest znaczący. Wynik niemiarodajny.

## 5. Diagnostyka
Raport wektoryzacji (`vec_report_v1b.txt`): dla pętli stencila **kod 501 zniknął**. Zostały
1200 (najgłębsza pętla) i 1106 (pętle zewnętrzne) – tak samo jak w v0. Kod 501 w linii 59
dotyczy pętli po krokach czasu (wywołuje funkcję, nie da się jej wektoryzować – bez znaczenia).

## 6. Wnioski i decyzja
Dwa różne ograniczenia, zależnie od liczby wątków:

1. **Mało wątków (do ~4) – ograniczają obliczenia.** 4 wątki na dużych siatkach to ~3100–3200 MLUPS,
   czyli ~92% ideału dla 4 rdzeni P liczących skalarnie (4 × 841). Wydajność nie zależy od rozmiaru
   siatki. Kod liczy po jednym punkcie na instrukcję (kod 1200 – brak wektoryzacji).
2. **Dużo wątków – ogranicza pamięć, a dokładniej ponowne czytanie tych samych danych.**
   Przy 12 wątkach wydajność spada z rozmiarem siatki: 4775 → 3092 MLUPS (−35%) dla 128³ → 512³.
   Wyjaśnienie: punkt potrzebuje sąsiadów z warstwy z−1 i z+1. Jedna warstwa siatki 512³ to
   512 × 512 × 4 B = 1 MB, więc każdy wątek potrzebuje ~3 MB „okna” w pamięci podręcznej.
   12 wątków × 3 MB = 36 MB > 18 MB L3 – warstwy wypadają z cache i są czytane z RAM ponownie.
   Dla 128³ cała siatka (16 MB) mieści się w L3. Dla 512³ i 12 wątków efektywne 24,7 GB/s
   oznacza ~15 B rzeczywistego ruchu na punkt (zamiast minimalnych 8–12 B), jeśli przyjąć
   limit ~45 GB/s ze STREAM. Hager & Wellein [2] analizują ten sam efekt dla algorytmu Jacobiego.

**Decyzja – v2 w dwóch krokach (zgodnie z planem z M2: „pamięć podręczna i instrukcje wektorowe”):**
- **v2a – wektoryzacja:** odpowiedź na ograniczenie 1 (obliczenia). Usunięcie kodu 1200.
- **v2b – blokowanie pod cache:** odpowiedź na ograniczenie 2 (ponowne czytanie warstw z RAM).
  Liczenie siatki pasami w osi y, tak żeby okno 3 warstw każdego wątku mieściło się w cache.

Kolejność: najpierw v2a, bo po wektoryzacji wątki będą szybsze i wcześniej trafią na ścianę
pamięci – wtedy efekt blokowania będzie lepiej widoczny i łatwiej go zmierzyć osobno.

## 7. Powtórzenie na komputerze do hybrydy (MICHAL_PC: Ryzen 5 5600X)
`python scripts/run_series.py v1b --sizes 512 --steps 100 --threads 1 2 3 4 6 12` (`results/v1b_MICHAL_PC.csv`).

| wątki | v1b MLUPS | v1 MLUPS | v1b / v1 | GB/s ef. | % STREAM (24,5 GB/s) |
|---|---|---|---|---|---|
| 1 | **1 081** | 646 | 1,67× | 8,6 | 35% |
| 2 | 2 048 | 913 | 2,24× | 16,4 | 67% |
| 3 | **2 526** | 1 917 | 1,32× | 20,2 | **82%** |
| 4 | 2 518 | 2 274 | 1,11× | 20,1 | 82% |
| 6 | 2 005 | 1 910 | 1,05× | 16,0 | 65% |
| 12 | 1 446 | 1 451 | 1,00× | 11,6 | 47% |

- **Poprawka działa także na Ryzenie:** 1 wątek v1b = v0 (1 081 wobec 1 063 MLUPS) – narzut regionu równoległego zniknął.
- Zysk z v1b jest największy przy małej liczbie wątków (tam v1 było ograniczone obliczeniami); przy 6–12 wątkach
  obie wersje są ograniczone pamięcią i równe.
- Najlepiej: 3 wątki, 2 526 MLUPS = 82% STREAM, **2,38× względem v0** (laptop: 3 104 MLUPS, 4 wątki).
