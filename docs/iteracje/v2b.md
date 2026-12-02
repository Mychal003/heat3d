# v2b – OpenMP + AVX2 + blokowanie pod cache (oś y)

**Autor:** Natalia Polańska  
**Commit / tag:** `v2b`  
**Komputer:** YOGA-Natalcia (i5-13500H), tryb „Wydajność”, ładowarka

## 1. Punkt wyjścia
[v2a.md](v2a.md), sekcja 6: po wektoryzacji ogranicza pamięć. Dla n = 512 v2a osiąga 70% (4 wątki)
i 57% (12 wątków) przepustowości STREAM. Przyczyna: okno 3 warstw (~3 MB na wątek) nie mieści się
w cache, więc warstwy z−1, z+1 są czytane z RAM ponownie.

## 2. Zmiana
Siatka liczona pasami o wysokości B wierszy w osi y. Dla każdego pasa wątki przechodzą swoje
warstwy z tylko w obrębie pasa. Okno wątku: 3 × B × n × 4 B (B = 16, n = 512 → 96 KB, mieści się w L2).
Koszt: bariera po każdym pasie (n/B barier na krok). Parametr `--block B` (początkowo domyślnie 16,
po pomiarach zmienione na 64 – sekcja 4.1).
Podstawa: Hager & Wellein [2] (blokowanie dla algorytmu Jacobiego).

## 3. Poprawność
`heat_v2b --check-ref` (także B = 7, n = 130 oraz B = 100 > n) → identyczne bit w bit z v0.

## 4. Pomiary
Dane: `results/v2b_YOGA-NATALCIA.csv`. 100 kroków, mediana z 3.

### 4.1 Dobór wysokości bloku B (n = 512), MLUPS

| B | okno wątku | 4 wątki | 12 wątków |
|---|---|---|---|
| bez blokowania (v2a_avx2) | ~3 MB | 3831 | 3119 |
| 4 | 24 KB | 3441 | 3795 |
| 8 | 48 KB | 3657 | 3989 |
| 16 | 96 KB | 3948 | 4151 |
| 32 | 192 KB | 4366 | 4200 |
| **64** | **384 KB** | **4400** | **4228** |

- Przy 12 wątkach blokowanie daje **+36%** (3119 → 4228), nawet najmniejszy blok pomaga.
- Za małe bloki są wolniejsze: więcej barier na krok (n/B: dla B = 4 to 128 barier) i więcej
  wierszy brzegowych y±1 czytanych podwójnie (narzut (B+2)/B: dla B = 4 aż 50%).
- Od B = 32 wynik się wypłaszcza. B = 64 (okno 384 KB) mieści się w L2 rdzeni P (1,25 MB)
  i rdzeni E (2 MB na 4 rdzenie), więc większe bloki nie mają już czego poprawić.
- **Domyślne B zmienione z 16 na 64** (dobrane pomiarem). Na innym procesorze (np. Ryzen Michała,
  inne rozmiary cache) wartość trzeba sprawdzić tym samym przeglądem.

### 4.2 Różne rozmiary siatki (B = 16), MLUPS

| n | v2a_avx2 4 w. | v2b 4 w. | v2a_avx2 12 w. | v2b 12 w. |
|---|---|---|---|---|
| 128 | 7210 | 7760 | 7621 | 8669 |
| 256 | 2999* | 3771 | 3754 | 4069 |
| 384 | 3530 | 4168 | 3461 | 4328 |
| 512 | 3831 | 3944 | 3119 | 4200 |

Poprawa dla wszystkich rozmiarów; największa dla 12 wątków i dużych siatek – tam, gdzie
problem z cache był największy.

## 5. Wnioski i decyzja

### 5.1 Odległość od sufitu
Najlepsza konfiguracja (n = 512, B = 64, 4 wątki): **35,2 GB/s efektywnie = 81% przepustowości
STREAM copy** (43,6 GB/s). 12 wątków: 33,8 GB/s = 78%.

Więcej niż 4 wątki praktycznie nic nie daje – i to jest oczekiwane: sam benchmark STREAM
osiąga swoje maksimum już przy 4 wątkach ([v1.md](v1.md), sekcja 5.2). Program ograniczony
pamięcią nie może skalować się dalej niż pamięć.

### 5.2 Podsumowanie gałęzi CPU (n = 512, czas jednego kroku)

| wersja | najlepsza konfiguracja | ms / krok | przyspieszenie vs v0 | % STREAM |
|---|---|---|---|---|
| v0 | 1 wątek, rdzeń P | 165,4 | 1,00 | 15% |
| v1 | 16 wątków | 47,4 | 3,49 | 51% |
| v1b | 12 wątków | 42,9 | 3,85 | 57% |
| v2a_avx2 | 4 wątki | 34,6 | 4,78 | 70% |
| **v2b** | **4 wątki, B = 64** | **30,1** | **5,49** | **81%** |

### 5.3 Decyzja: koniec optymalizacji CPU
Program jest ograniczony przepustowością pamięci i osiąga ~81% zmierzonego maksimum.
Pozostałe ~19% to głównie bariery między blokami, podwójnie czytane wiersze brzegowe bloków
i różnice między prostym kopiowaniem (STREAM) a stencilem. Każda z dotychczasowych technik
została już wykorzystana.

Dalsze przyspieszenie wymagałoby zmniejszenia liczby bajtów czytanych z RAM na jedną aktualizację
punktu poniżej „1 odczyt + 1 zapis na krok”. Jedyna znana droga to **blokowanie w czasie**
(liczenie kilku kroków czasu na fragmencie siatki, zanim opuści cache). To zmienia strukturę
całego algorytmu (zależności między krokami, nakładające się obszary brzegowe) i wykracza poza
zakres projektu – odnotowujemy jako możliwy kierunek dalszych prac.

**v2b jest końcową wersją CPU** – to ją wykorzystamy jako część CPU w wersjach hybrydowych v5–v7.
