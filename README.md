# heat3d – hybrydowa symulacja dyfuzji ciepła w 3D (CPU + GPU)

Projekt z przedmiotu *Obliczenia superkomputerowe*.
Autorzy: Natalia Polańska (272567), Michał Pawlik (272566).

Równanie ciepła w sześcianie [0,1]³ rozwiązywane jawnym schematem różnic skończonych (FTCS,
stencil 7-punktowy), w kolejnych wersjach od sekwencyjnej do hybrydowej CPU+GPU.

## Wersje

| Wersja | Opis | Stan |
|---|---|---|
| v0 | sekwencyjna, jeden rdzeń (wzorzec poprawności) | ✅ |
| v1 | CPU, OpenMP | ✅ |
| v1b | CPU, OpenMP + lokalne kopie parametrów (naprawa narzutu MSVC) | ✅ |
| v2a | CPU, OpenMP + wektoryzacja (SSE2 / AVX2) | ✅ |
| v2b | CPU, v2a (AVX2) + blokowanie pod cache w osi y | ✅ |
| v3 | GPU, podstawowa (każdy wątek liczy jeden punkt) | ✅ |
| v4 | GPU, blokowanie 2.5D (pamięć współdzielona + rejestry wzdłuż osi z) | ✅ |
| v5 | CPU+GPU, wymiana brzegów po każdym kroku (podział wzdłuż z, `--cpu-layers`) | ✅ |
| v6 | CPU+GPU, wymiana brzegów w tle (3 strumienie CUDA, zdarzenia zamiast synchronizacji co krok) | ✅ |
| v7 | CPU+GPU, automatyczny dobór podziału w trakcie obliczeń (`--margin`) | ✅ |

Notatki z każdej iteracji (pomiary, profilowanie, wnioski, decyzje): [`docs/iteracje/`](docs/iteracje/).

## Struktura

```
src/bench/      benchmarki sprzętu (STREAM – przepustowość RAM; stream_gpu – przepustowość pamięci karty)
src/common_gpu/  narzędzia CUDA (sprawdzanie błędów, pomiar czasu na GPU)
colab/          notatnik Google Colab do testów poprawności wersji GPU
src/common/     wspólny kod: siatka, parametry, warunek początkowy, weryfikacja, pomiar czasu, CSV
src/v0_seq/ …   kolejne wersje – każda w osobnym katalogu, poprzednie zostają bez zmian
docs/podsumowanie_MICHAL_PC.md  zbiorcza tabela v0–v7 na komputerze z RTX 3060
docs/iteracje/  notatki z iteracji (SZABLON.md + v0.md, v1.md, ...)
tests/          testy bez karty graficznej: emulator strumieni CUDA (emu_streams.hpp), test_v6_protocol, test_v7_balance
profiling/      wyniki profilowania (zrzuty ekranu, eksporty CSV) dla każdej wersji
scripts/        skrypty Pythona: test zbieżności, serie pomiarów
results/        pliki CSV z pomiarami
```

## Budowanie (Windows, VS Code)

Wymagane: **Build Tools for Visual Studio** (pakiet „Programowanie aplikacji klasycznych w C++”),
VS Code z rozszerzeniami **C/C++** i **CMake Tools**.

1. Otwórz folder projektu w VS Code.
2. `Ctrl+Shift+P` → **CMake: Select a Kit** → wybierz *Visual Studio Build Tools … – amd64*.
3. `Ctrl+Shift+P` → **CMake: Select Variant** → **Release** (ważne – pomiary w Debug nie mają sensu).
4. `Ctrl+Shift+P` → **CMake: Build** (albo `F7`).
5. Plik wykonywalny: `build\bin\Release\heat_v0.exe`.

Z terminala (Linux albo „Developer PowerShell for VS”):

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Wersje GPU (v3+) budują się tylko, gdy zainstalowany jest CUDA Toolkit – bez niego CMake je pomija.

## Uruchamianie

```
build\bin\Release\heat_v0.exe --n 128 --steps 100
build\bin\Release\heat_v0.exe --help
```

Program wypisuje czas (mediana z kilku powtórzeń po rozgrzewce), wydajność w MLUPS,
efektywną przepustowość w GB/s oraz wynik sprawdzenia poprawności.

Skrypty (Python 3, tylko biblioteka standardowa):

```
python scripts/convergence.py v0                          # test zbieżności ~dx^2
python scripts/run_series.py v0 --sizes 64 128 256 --steps 50
python scripts/run_series.py v1 --sizes 512 --threads 1 2 4 8 16   # skalowanie
python scripts/profile_vtune.py v1 --n 256 --threads 16             # profil (Intel VTune)
python scripts/compare_versions.py --versions v4 v6 v7 --n 512 --rounds 5  # porownanie wersji na zmiane
```

Porównanie z wersją wzorcową v0 punkt po punkcie: dodaj `--check-ref`.

## Poprawność

Warunek początkowy `sin(πx)·sin(πy)·sin(πz)` z zerowymi brzegami ma znane rozwiązanie dokładne,
w którym maleje tylko amplituda. Każde uruchomienie porównuje wynik z:

- **rozwiązaniem dyskretnym schematu** – różnica to wyłącznie zaokrąglenia `float`
  (rzędu 1e-7…1e-5); większy błąd oznacza błąd w kodzie,
- **rozwiązaniem analitycznym** – różnica to błąd metody, malejący jak dx².

Wersje od v1 porównuje się dodatkowo z v0 punkt po punkcie (`--check-ref`). Wersje GPU różnią się od v0
o ~1e-7 przez instrukcje FMA (docs/iteracje/v3.md); z `-DHEAT_CUDA_NO_FMA=ON` są identyczne bit w bit.
