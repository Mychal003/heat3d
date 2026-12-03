"""Wspólne funkcje skryptów: szukanie zbudowanego programu danej wersji w build/bin."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent


def find_exe(version: str, prefix: str = "heat_") -> Path:
    """Szuka build/bin/<prefix><version> (Linux) albo build/bin/Release/<...>.exe (Windows, VS)."""
    name = f"{prefix}{version}"
    candidates = [
        ROOT / "build" / "bin" / "Release" / f"{name}.exe",
        ROOT / "build" / "bin" / f"{name}.exe",
        ROOT / "build" / "bin" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    sys.exit(f"Nie znaleziono {name} w build/bin – najpierw zbuduj projekt (Release).")
