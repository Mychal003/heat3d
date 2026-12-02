# vX – <krótka nazwa>

**Data:** RRRR-MM-DD  
**Autor:** …  
**Commit / tag:** `vX`  
**Komputer:** (np. YOGA-Natalcia: i5-13500H, 16 GB / PC Michała: Ryzen 5 5600X + RTX 3060)

## 1. Punkt wyjścia
Jakie wąskie gardło wskazało profilowanie poprzedniej wersji (link do jej notatki)?

## 2. Zmiana
Co zmieniliśmy w kodzie i dlaczego to powinno pomóc. Odwołanie do źródła z M2 ([1]–[7]).

## 3. Poprawność
- porównanie z rozwiązaniem dyskretnym / analitycznym (wynik z programu),
- porównanie z v0 (gdy dotyczy).

## 4. Pomiary
Polecenie użyte do pomiaru, tabela wyników (czas, MLUPS, GB/s) dla kilku rozmiarów siatki.
Porównanie z poprzednią wersją (przyspieszenie).

| n | czas [s] | ms/krok | MLUPS | GB/s | przysp. vs poprz. |
|---|---|---|---|---|---|

## 5. Profilowanie
Narzędzie, ustawienia, najważniejsze liczby, zrzuty ekranu w `profiling/vX/`.

## 6. Wnioski i decyzja
Gdzie jest teraz wąskie gardło? Co robimy w następnej iteracji – albo dlaczego kończymy optymalizację.
