"""Test zbieżności: czy błąd względem rozwiązania analitycznego maleje jak dx^2.

Zagęszczamy siatkę dwukrotnie, zachowując ten sam czas fizyczny T.
Przy stałym r krok czasu dt = r*dx^2, więc liczba kroków rośnie 4 razy.
Dla schematu drugiego rzędu w przestrzeni stosunek kolejnych błędów powinien wynosić ~4.

Użycie:  python scripts/convergence.py v0
"""
import re
import subprocess
import sys

from _util import find_exe

version = sys.argv[1] if len(sys.argv) > 1 else "v0"
exe = find_exe(version)

R = 0.1
T = 0.025  # czas fizyczny
print(f"Test zbieznosci dla {version} (T = {T}, r = {R})\n")
print(f"{'n':>5} {'dx':>10} {'kroki':>7} {'blad rel L2':>13} {'stosunek':>9}")

prev = None
for n in [17, 33, 65, 129]:
    dx = 1.0 / (n - 1)
    steps = round(T / (R * dx * dx))
    out = subprocess.run(
        [str(exe), "--n", str(n), "--steps", str(steps), "--r", str(R), "--reps", "1", "--warmup", "0"],
        capture_output=True, text=True, check=True,
    ).stdout
    err = float(re.search(r"analityczne.*?rel L2 = ([0-9.eE+-]+)", out).group(1))
    ratio = f"{prev / err:9.2f}" if prev else " " * 9
    print(f"{n:>5} {dx:>10.5f} {steps:>7} {err:>13.3e} {ratio}")
    prev = err

print("\nOczekiwany stosunek ~4 (blad ~ dx^2). Na najwiekszej siatce moze odbiegac,")
print("bo przy tysiacach krokow zaczynaja dominowac bledy zaokraglen float.")
