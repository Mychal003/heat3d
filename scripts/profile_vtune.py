"""Profilowanie wybranej wersji w Intel VTune (analiza Hotspots) z linii poleceń.

Zapisuje do profiling/<wersja>/:
  - vtune_summary.txt   – podsumowanie (czas, wykorzystanie CPU, najcięższe funkcje)
  - vtune_hotspots.csv  – czas w poszczególnych funkcjach
  - vtune_raw/          – surowy wynik (do otwarcia w GUI VTune; nie trafia do gita)

Użycie:
  python scripts/profile_vtune.py v0 --n 256 --steps 50
  python scripts/profile_vtune.py v1 --n 256 --steps 50 --threads 16

Wymaga zainstalowanego Intel VTune Profiler (darmowy). Skrypt szuka vtune.exe w PATH
i w domyślnych katalogach instalacji oneAPI.
"""
import argparse
import glob
import shutil
import subprocess
import sys
from pathlib import Path

from _util import ROOT, find_exe

ap = argparse.ArgumentParser()
ap.add_argument("version")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()


def find_vtune():
    exe = shutil.which("vtune")
    if exe:
        return exe
    patterns = [
        r"C:\Program Files (x86)\Intel\oneAPI\vtune\*\bin64\vtune.exe",
        r"C:\Program Files\Intel\oneAPI\vtune\*\bin64\vtune.exe",
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    sys.exit("Nie znaleziono VTune. Zainstaluj Intel VTune Profiler albo dodaj vtune do PATH.")


vtune = find_vtune()
app = find_exe(args.version)
out_dir = ROOT / "profiling" / args.version
raw = out_dir / "vtune_raw"
out_dir.mkdir(parents=True, exist_ok=True)
if raw.exists():
    shutil.rmtree(raw)

# Jedno powtórzenie bez rozgrzewki i bez weryfikacji – profilujemy samą symulację.
app_args = [str(app), "--n", str(args.n), "--steps", str(args.steps),
            "--reps", "1", "--warmup", "0", "--no-verify", "--threads", str(args.threads)]

print(">> zbieranie profilu (hotspots)...")
subprocess.run([vtune, "-collect", "hotspots", "-result-dir", str(raw), "--", *app_args], check=True)

print(">> raport summary...")
subprocess.run([vtune, "-report", "summary", "-result-dir", str(raw),
                "-format", "text", "-report-output", str(out_dir / "vtune_summary.txt")], check=True)

print(">> raport hotspots...")
subprocess.run([vtune, "-report", "hotspots", "-result-dir", str(raw),
                "-format", "csv", "-csv-delimiter", "comma",
                "-report-output", str(out_dir / "vtune_hotspots.csv")], check=True)

# Krótki opis uruchomienia – żeby było wiadomo, skąd profil.
(out_dir / "vtune_command.txt").write_text(" ".join(app_args) + "\n", encoding="utf-8")

print(f"\nGotowe. Wyniki w {out_dir}")
print("Wyślij zawartość vtune_summary.txt (i ewentualnie vtune_hotspots.csv).")
print(f"Szczegóły graficznie: otwórz {raw} w VTune GUI.")
