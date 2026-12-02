"""Seria pomiarów przepustowości pamięci (bench_stream) dla różnej liczby wątków i przypięć.

Użycie (Windows, laptop i5-13500H):
  python scripts/run_stream.py --threads 1 2 4 8 12 16
  python scripts/run_stream.py --threads 1 2 4 8 --affinity FF      # tylko rdzenie P
  python scripts/run_stream.py --threads 1 2 4 8 --affinity FF00    # tylko rdzenie E

Wyniki: results/stream_<komputer>.csv
"""
import argparse
import os
import platform
import subprocess

from _util import ROOT, find_exe

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
ap.add_argument("--mb", type=int, default=256)
ap.add_argument("--affinity", default=None)
ap.add_argument("--machine", default=os.environ.get("COMPUTERNAME", platform.node()))
args = ap.parse_args()

exe = find_exe("stream", prefix="bench_")
label = args.machine + (f"[aff={args.affinity}]" if args.affinity else "")
csv = str(ROOT / "results" / f"stream_{args.machine}.csv")
os.makedirs(os.path.dirname(csv), exist_ok=True)

for t in args.threads:
    cmd = [str(exe), "--mb", str(args.mb), "--threads", str(t), "--machine", label, "--csv", csv]
    if args.affinity:
        if os.name != "nt":
            raise SystemExit("--affinity dziala tylko na Windows")
        cmd = ["cmd", "/c", "start", "", "/wait", "/b", "/affinity", args.affinity] + cmd
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print()

print(f"Gotowe. Wyniki w {csv}")
