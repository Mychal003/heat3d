"""Seria pomiarów jednej wersji dla kilku rozmiarów siatki (i opcjonalnie liczby wątków).

Wyniki dopisywane są do pliku CSV (domyślnie results/<wersja>_<komputer>.csv).

Przykłady:
  python scripts/run_series.py v0 --sizes 64 128 256 --steps 50 --affinity 1
  python scripts/run_series.py v1 --sizes 256 --threads 1 2 4 8 16
  python scripts/run_series.py v4 --sizes 512 --zchunk 16 32 64 128 510
  python scripts/run_series.py v5 --sizes 512 --cpu-layers 0 8 16 24 32 36 40 48 64
  python scripts/run_series.py v7 --sizes 512 --margin 0.02 0.05 0.07 0.10 0.15

--affinity MASKA (tylko Windows) przypina program do wybranych procesorów logicznych.
Maska szesnastkowa, bit k = procesor logiczny k. Na i5-13500H (zmierzone, docs/iteracje/v0.md):
  1     = procesor 0 (rdzeń P)
  FF    = procesory 0-7  (4 rdzenie P z Hyper-Threading)
  FF00  = procesory 8-15 (8 rdzeni E)
  FFFF  = wszystkie
Maska trafia też do kolumny "machine" w CSV, np. YOGA-NATALCIA[aff=1].
"""
import argparse
import itertools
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
ap.add_argument("--affinity", default=None, help="maska procesorów (hex), tylko Windows")
ap.add_argument("--block", type=int, nargs="+", default=[0], help="[v2b] wysokości bloku w osi y")
ap.add_argument("--zchunk", type=int, nargs="+", default=[0], help="[v4] długości odcinka osi z")
ap.add_argument("--cpu-layers", type=int, nargs="+", default=[-1], help="[v5] liczby warstw z liczonych przez CPU")
ap.add_argument("--margin", type=float, nargs="+", default=[-1.0], help="[v7] zapas CPU przy doborze podziału")
args = ap.parse_args()

exe = find_exe(args.version)
label = args.machine + (f"[aff={args.affinity}]" if args.affinity else "")
csv = args.csv or str(ROOT / "results" / f"{args.version}_{args.machine}.csv")
os.makedirs(os.path.dirname(csv), exist_ok=True)

for n, b, zc, cl, mg, t in itertools.product(args.sizes, args.block, args.zchunk, args.cpu_layers, args.margin,
                                             args.threads):
        cmd = [str(exe), "--n", str(n), "--steps", str(args.steps), "--reps", str(args.reps),
               "--threads", str(t), "--machine", label, "--csv", csv]
        if b > 0:
            cmd += ["--block", str(b)]
        if zc > 0:
            cmd += ["--zchunk", str(zc)]
        if cl >= 0:
            cmd += ["--cpu-layers", str(cl)]
        if mg >= 0:
            cmd += ["--margin", str(mg)]
        if args.affinity:
            if os.name != "nt":
                raise SystemExit("--affinity dziala tylko na Windows")
            # "start /wait /b /affinity" uruchamia program przypiety do podanych procesorow.
            # Pusty "" to tytul okna – bez niego start uznalby sciezke w cudzyslowie
            # (nasza ma spacje) za tytul, a nie za program.
            cmd = ["cmd", "/c", "start", "", "/wait", "/b", "/affinity", args.affinity] + cmd
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print()

print(f"Gotowe. Wyniki w {csv}")
