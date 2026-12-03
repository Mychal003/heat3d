# heat3d – hybrydowa symulacja dyfuzji ciepła w 3D (CPU + GPU)

Projekt z przedmiotu *Obliczenia superkomputerowe*.
Autorzy: Natalia Polańska (272567), Michał Pawlik (272566).

Równanie ciepła w sześcianie [0,1]³ jest rozwiązywane jawnym schematem różnic skończonych (FTCS,
stencil 7-punktowy). Kolejne wersje prowadzą od programu sekwencyjnego do obliczeń na CPU i GPU jednocześnie.

## Wersje

| Wersja | Opis |
|---|---|
| v0 | sekwencyjna, jeden rdzeń (wzorzec poprawności) |
| v1 | CPU, OpenMP |
| v1b | CPU, OpenMP z lokalnymi kopiami parametrów (usunięcie narzutu MSVC) |
| v2a | CPU, OpenMP + wektoryzacja (SSE2 / AVX2) |
| v2b | CPU, v2a (AVX2) + blokowanie pod cache w osi y |
| v3 | GPU, wersja podstawowa (jeden wątek na punkt) |
| v4 | GPU, blokowanie 2.5D (pamięć współdzielona + rejestry wzdłuż osi z) |
| v5 | CPU+GPU, wymiana warstw brzegowych po każdym kroku (podział wzdłuż z, `--cpu-layers`) |
| v6 | CPU+GPU, wymiana warstw brzegowych w tle (3 strumienie CUDA, zdarzenia zamiast synchronizacji co krok) |
| v7 | CPU+GPU, automatyczny dobór podziału w trakcie obliczeń (`--margin`) |

Opis każdej wersji (pomiary, profilowanie, wnioski): [`docs/iteracje/`](docs/iteracje/).
Zestawienie wszystkich wersji: [`docs/podsumowanie.md`](docs/podsumowanie.md).

## Sprzęt

| Etykieta w wynikach | Sprzęt | Do czego |
|---|---|---|
| `R5-5600X` | AMD Ryzen 5 5600X (6 rdzeni, 32 MB L3), DDR4-3000 2 × 8 GB, NVIDIA RTX 3060 12 GB | wszystkie wersje, w tym GPU i hybrydy |
| `I5-13500H` | laptop, Intel Core i5-13500H (4 rdzenie P + 8 E) | pierwsze pomiary wersji CPU (v0–v2b) |

Skrypty biorą etykietę z nazwy komputera. Żeby nowe wyniki trafiły do tych samych plików, trzeba podać ją
jawnie, np. `--machine R5-5600X`.

## Struktura

```
src/common/     wspólny kod: siatka, parametry, warunek początkowy, weryfikacja, pomiar czasu, CSV
src/common_gpu/ narzędzia CUDA (sprawdzanie błędów, pomiar czasu na GPU, tablice na karcie)
src/v0_seq/ …   kolejne wersje, każda w osobnym katalogu (poprzednie zostają bez zmian)
src/bench/      benchmarki sprzętu: STREAM (pamięć RAM) i stream_gpu (pamięć karty)
docs/iteracje/  opisy wersji (SZABLON.md, v0.md, v1.md, ...)
docs/podsumowanie.md   zestawienie v0–v7 na komputerze z RTX 3060
docs/stan_projektu.md  stan prac względem opisu projektu (M1) i przeglądu literatury (M2)
colab/          notatnik Google Colab do testów poprawności wersji GPU
tests/          testy bez karty graficznej: emulator strumieni CUDA, test_v6_protocol, test_v7_balance
profiling/      wyniki profilowania (zrzuty ekranu, eksporty CSV)
scripts/        skrypty Pythona: test zbieżności, serie pomiarów, porównanie wersji
results/        pliki CSV z pomiarami
```

## Budowanie (Windows)

Potrzebne: Build Tools for Visual Studio (pakiet „Programowanie aplikacji klasycznych w C++”), CMake,
a dla wersji GPU – CUDA Toolkit.

Z terminala „Developer PowerShell for VS”:

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Programy trafiają do `build\bin\Release\`. Pomiary mają sens tylko w konfiguracji Release.
Na Linuksie: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` i `cmake --build build`.

Wersje GPU (v3 i dalsze) budują się tylko wtedy, gdy CMake znajdzie CUDA. Jeśli `nvcc --version` działa,
a CMake z generatorem Visual Studio wypisuje „Brak CUDA”, brakuje integracji CUDA z Visual Studio (zdarza się,
gdy Visual Studio zainstalowano po CUDA). Trzeba wtedy skopiować (jako administrator) pliki z
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\extras\visual_studio_integration\MSBuildExtensions\`
do `C:\Program Files\Microsoft Visual Studio\2022\<edycja>\MSBuild\Microsoft\VC\v170\BuildCustomizations\`,
usunąć folder `build` i uruchomić CMake jeszcze raz. Innym wyjściem jest generator Ninja (`-G Ninja`).

Testy bez karty graficznej budują się zawsze: `test_v6_protocol.exe`, `test_v7_balance.exe`.

## Uruchamianie

```
build\bin\Release\heat_v0.exe --n 128 --steps 100
build\bin\Release\heat_v0.exe --help
```

Program wypisuje czas (mediana z kilku powtórzeń po rozgrzewce), wydajność w MLUPS
(mln aktualizacji punktów na sekundę), efektywną przepustowość w GB/s i wynik sprawdzenia poprawności.

Skrypty (Python 3, tylko biblioteka standardowa):

```
python scripts/convergence.py v0                                     # test zbieżności ~dx^2
python scripts/run_series.py v0 --sizes 64 128 256 --steps 50        # seria rozmiarów
python scripts/run_series.py v1 --sizes 512 --threads 1 2 4 6 12     # skalowanie z liczbą wątków
python scripts/compare_versions.py --versions v4 v6 v7 --n 512 --rounds 5   # porównanie wersji na zmianę
python scripts/profile_vtune.py v1 --n 256 --threads 16              # profil (Intel VTune, laptop)
```

## Poprawność

Warunek początkowy `sin(πx)·sin(πy)·sin(πz)` z zerowymi brzegami ma znane rozwiązanie dokładne, w którym
maleje tylko amplituda. Każde uruchomienie porównuje wynik z:

- rozwiązaniem dyskretnym schematu – różnica to wyłącznie zaokrąglenia `float` (rzędu 1e-7…1e-5),
  większa oznacza błąd w kodzie,
- rozwiązaniem analitycznym – różnica to błąd metody, malejący jak dx².

Opcja `--check-ref` porównuje dodatkowo wynik z v0 punkt po punkcie. Wersje CPU dają wynik identyczny bit w bit.
Wersje GPU różnią się od v0 o ~1e-7 przez instrukcje FMA ([docs/iteracje/v3.md](docs/iteracje/v3.md));
po kompilacji z `-DHEAT_CUDA_NO_FMA=ON` są identyczne bit w bit.
