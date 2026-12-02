"""Seria pomiarów jednej wersji dla kilku rozmiarów siatki (i opcjonalnie liczby wątków).

Wyniki dopisywane są do pliku CSV (domyślnie results/<wersja>_<komputer>.csv).

Przykłady:
  python scripts/run_series.py v0 --sizes 64 128 256 --steps 50
  python scripts/run_series.py v1 --sizes 256 --threads 1 2 4 8 16
"""
import argparse
import os
import platform
import subprocess

from _util import ROOT, find_exe

ap = argparse.ArgumentParser()
ap.add_argument("version")
ap.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256])
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--threads", type=int, nargs="+", default=[0])
ap.add_argument("--machine", default=os.environ.get("COMPUTERNAME", platform.node()))
ap.add_argument("--csv", default=None)
args = ap.parse_args()

exe = find_exe(args.version)
csv = args.csv or str(ROOT / "results" / f"{args.version}_{args.machine}.csv")
os.makedirs(os.path.dirname(csv), exist_ok=True)

for n in args.sizes:
    for t in args.threads:
        cmd = [str(exe), "--n", str(n), "--steps", str(args.steps), "--reps", str(args.reps),
               "--threads", str(t), "--machine", args.machine, "--csv", csv]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print()

print(f"Gotowe. Wyniki w {csv}")
