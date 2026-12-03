"""Uczciwe porównanie kilku wersji: uruchamiane NA ZMIANĘ, w kilku rundach.

Po co: szybkość komputera zmienia się między uruchomieniami o kilka procent (temperatura, taktowanie,
programy w tle – docs/iteracje/v7.md, sekcja 4.2b). Różnice między v4, v6 i v7 są tego samego rzędu (3–5%),
więc mierzenie każdej wersji osobno, jedna po drugiej, może dać przypadkowy wynik. Tu każda runda uruchamia
wszystkie wersje po kolei, a kolejność przesuwa się co rundę (żeby żadna wersja nie była zawsze pierwsza).

Miara: "same obliczenia" = (mediana czasu − mediana transferów na początku i końcu) / liczba kroków [ms/krok].

Przykład:
  python scripts/compare_versions.py --versions v4 v6 v7 --n 512 --steps 100 --rounds 5

Wyniki: results/porownanie_<komputer>.csv (surowe wiersze z programu) + tabela na ekranie.
"""
import argparse
import csv
import os
import platform
import statistics
import subprocess

from _util import ROOT, find_exe

ap = argparse.ArgumentParser()
ap.add_argument("--versions", nargs="+", default=["v4", "v6", "v7"])
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--machine", default=os.environ.get("COMPUTERNAME", platform.node()))
ap.add_argument("--csv", default=None)
args = ap.parse_args()

csv_path = args.csv or str(ROOT / "results" / f"porownanie_{args.machine}.csv")
os.makedirs(os.path.dirname(csv_path), exist_ok=True)
exes = {v: find_exe(v) for v in args.versions}

# Etykieta komputera zawiera numer rundy – po niej odróżniamy wiersze tej serii od starszych w tym samym pliku.
tag = f"{args.machine}[por]"
for rnd in range(args.rounds):
    order = args.versions[rnd % len(args.versions):] + args.versions[:rnd % len(args.versions)]
    for v in order:
        cmd = [str(exes[v]), "--n", str(args.n), "--steps", str(args.steps), "--reps", str(args.reps),
               "--machine", f"{tag}{rnd}", "--csv", csv_path, "--no-verify"]
        print(f">> runda {rnd + 1}/{args.rounds}: {v}")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

# Podsumowanie: tylko wiersze tej serii (etykiety tag0..tag{rounds-1}) i tego n / liczby kroków.
times = {v: [] for v in args.versions}
with open(csv_path, newline="") as f:
    for row in csv.DictReader(f):
        if not row["machine"].startswith(tag) or int(row["n"]) != args.n or int(row["steps"]) != args.steps:
            continue
        v = row["version"].split("[")[0]
        if v in times:
            ms = (float(row["time_median_s"]) - float(row["transfer_median_s"])) / args.steps * 1e3
            times[v].append(ms)

base = statistics.median(times[args.versions[0]]) if times[args.versions[0]] else None
print(f"\nn = {args.n}, {args.steps} krokow, {args.rounds} rund (wersje na zmiane), miara: same obliczenia [ms/krok]")
print(f"{'wersja':8} {'mediana':>8} {'min':>8} {'max':>8} {'rund':>5} {'vs ' + args.versions[0]:>10}")
for v in args.versions:
    t = times[v]
    if not t:
        print(f"{v:8} brak danych")
        continue
    med = statistics.median(t)
    rel = f"{(base / med - 1) * 100:+.1f}%" if base else ""
    print(f"{v:8} {med:8.3f} {min(t):8.3f} {max(t):8.3f} {len(t):5d} {rel:>10}")
print(f"\nSurowe wyniki: {csv_path}")
print("Uwaga: jesli plik zawiera wiersze z wczesniejszych serii z ta sama etykieta, usun go przed nowa seria.")
