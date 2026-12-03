#pragma once
// Wersja wzorcowa (ten sam algorytm co v0), używana przez --check-ref do porównania
// wyniku dowolnej wersji z v0 punkt po punkcie. Skopiowana tutaj, żeby nie zmieniać plików v0.

#include "grid.hpp"

void reference_simulate(Grid& u, Grid& tmp, int steps, float r);
