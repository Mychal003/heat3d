# Podsumowanie wersji v0–v7 na jednym komputerze (MICHAL_PC)

**Sprzęt:** AMD Ryzen 5 5600X (6 rdzeni / 12 wątków, 32 MB L3), DDR4-3000 2 × 8 GB, NVIDIA RTX 3060 12 GB (PCIe 4.0),
Windows, MSVC 19.38, CUDA 12.6.
**Problem:** n = 512 (510³ = 132,7 mln punktów wewnętrznych), 100 kroków, `float`.
**Miara:** czas jednego kroku bez jednorazowych transferów na początku i końcu („same obliczenia”), mediana z 3 pomiarów
(+1 rozgrzewka). MLUPS = mln aktualizacji punktów na sekundę; GB/s ef. = MLUPS × 8 B (minimalny ruch: 1 odczyt + 1 zapis).

## Sufity (zmierzone)
| urządzenie | benchmark | wynik |
|---|---|---|
| RAM (CPU) | STREAM copy, najlepiej 3 wątki | **24,5 GB/s** ([iteracje/v2b.md](iteracje/v2b.md) 6.1) |
| pamięć karty (GPU) | STREAM copy na GPU (`bench_stream_gpu`) | **331,2 GB/s** = 92% teoretycznych 360 ([iteracje/v4.md](iteracje/v4.md) 4.1) |
| razem (hybryda) | suma | 355,7 GB/s |

## Ścieżka optymalizacji

| wersja | co zmienia | konfiguracja | ms/krok | MLUPS | GB/s ef. | % sufitu | vs v0 | vs poprzednia |
|---|---|---|---|---|---|---|---|---|
| v0 | sekwencyjna | 1 wątek | 124,80 | 1 063 | 8,5 | 35%¹ | 1,00× | – |
| v1 | OpenMP | 4 wątki | 58,34 | 2 274 | 18,2 | 74% | 2,14× | 2,14× |
| v1b | lokalne kopie parametrów | 3 wątki | 52,52 | 2 526 | 20,2 | 82% | 2,38× | 1,11× |
| v2a | wektoryzacja SIMD | 2 wątki | 47,91 | 2 769 | 22,1 | 90% | 2,60× | 1,10× |
| v2b | + blokowanie w osi y | 2 wątki, B = 64 | 47,44 | 2 796 | 22,4 | **91%** | 2,63× | 1,01× |
| v3 | GPU, wątek na punkt | – | 6,47 | 20 490 | 163,9 | 49% | 19,3× | 7,33× |
| v4 | GPU, blokowanie 2.5D | Z = 32 | 3,71² | 35 736 | 285,9 | **86%** | 33,6× | 1,74× |
| v5 | hybryda, wymiana po kroku | L = 24 warstw CPU | 3,68 | 36 037 | 288,3 | 81%³ | 33,9× | 1,01× |
| v6 | hybryda, wymiana w tle | L = 31 (6%) | **3,53**² | **37 621** | **301,0** | 85%³ | **35,4×** | 1,04× |
| v7 | hybryda, dobór automatyczny | start L = 31 | 3,60² | 36 807 | 294,5 | 83%³ | 34,6× | 0,98× |

¹ v0 jest ograniczona obliczeniami, nie pamięcią – % sufitu tylko dla porządku.
² v4, v6, v7 – porównanie na zmianę w 5 rundach (`scripts/compare_versions.py`, rozrzut < 1%); pozostałe wiersze z osobnych
  serii pomiarów (zmienność komputera między uruchomieniami: kilka procent).
³ względem sumy sufitów CPU + GPU (355,7 GB/s).

Źródła: `results/v0…v2b_MICHAL_PC.csv`, `v3_MICHAL_PC.csv` (n = 512), `v4_MICHAL_PC.csv`, `v5_MICHAL_PC.csv` (L = 24),
`porownanie_MICHAL_PC.csv` (v4, v6, v7).

## Najważniejsze wnioski
1. **Obie gałęzie kończą blisko sufitu pamięci swojego urządzenia:** CPU 91% (v2b), GPU 86% (v4). Program jest ograniczony
   przepustowością pamięci (8 B ruchu na ~8 operacji), więc dalsze przyspieszenie wymagałoby przesyłania mniej danych
   (np. blokowania w czasie), a nie szybszych obliczeń.
2. **Na CPU największe kroki to OpenMP (2,1×) i wektoryzacja** (2× na 1 wątku). Blokowanie (v2b) na Ryzenie daje tylko 1%
   (na laptopie 15%) – przy 2 wątkach okno 3 warstw mieści się w 32 MB L3 i bez niego ([iteracje/v2a.md](iteracje/v2a.md) 7).
3. **Karta jest ~13,5× szybsza od całego procesora** (v4 wobec v2b) – zgodnie ze stosunkiem przepustowości pamięci
   (331 / 24,5 = 13,5).
4. **Na GPU kluczowe było blokowanie 2.5D (1,74×):** v3 czytało każdy punkt ~3 razy, bo warstwy z nie mieściły się w L2
   karty (Nsight Compute: 2,96× odczytu – [iteracje/v3.md](iteracje/v3.md) 5).
5. **Hybryda daje najwyżej kilka procent:** CPU ma ~7% mocy GPU, więc górna granica zysku to ~+7,5%. Bez nakładania wymiany
   (v5) zysk zjadają koszty stałe; z wymianą w tle (v6) **+5,3%**; z doborem automatycznym (v7) +3,0% – ~2% to koszt
   szukania podziału, w zamian za odporność na zmienne warunki ([iteracje/v7.md](iteracje/v7.md) 4.6).
6. **Przyspieszenie całkowite: 35,4× względem v0** (v6), w tym 2,6× z optymalizacji CPU i 13,5× z przejścia na GPU.

## Porównanie z drugim komputerem (laptop YOGA-NATALCIA, Intel i5-13500H)
| | laptop | MICHAL_PC |
|---|---|---|
| v0 (1 wątek), MLUPS | 802 | 1 063 |
| STREAM copy (najlepiej) | 43,6 GB/s (4+ wątki) | 24,5 GB/s (3 wątki) |
| najlepsza wersja CPU | v2b, 4 wątki: 4 400 MLUPS | v2b, 2 wątki: 2 796 MLUPS |
| v2b / v2a (zysk z blokowania) | +15% | +1% |
| spowolnienie v1 na 1 wątku (MSVC) | −44% | −39% |

Laptop ma szybszą pamięć (43,6 wobec 24,5 GB/s w STREAM), więc wersje ograniczone pamięcią są tam szybsze, mimo wolniejszego rdzenia w kodzie
skalarnym (v0). Wnioski jakościowe (ograniczenie pamięcią, skuteczność v1b i wektoryzacji) powtarzają się na obu.
