"""Wspólne funkcje dla skryptów: szukanie pliku wykonywalnego danej wersji."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent


def find_exe(version: str) -> Path:
    """Szuka build/bin/heat_vX (Linux) albo build/bin/Release/heat_vX.exe (Windows, VS)."""
    name = f"heat_{version}"
    candidates = [
        ROOT / "build" / "bin" / "Release" / f"{name}.exe",
        ROOT / "build" / "bin" / f"{name}.exe",
        ROOT / "build" / "bin" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    sys.exit(f"Nie znaleziono {name} w build/bin – najpierw zbuduj projekt (Release).")
