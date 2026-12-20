"""Catat spesifikasi perangkat keras & perangkat lunak untuk pengukuran waktu
(menjawab Reviewer poin 3(4)).

Jalankan dari root proyek:
    python scripts-by-claude/00_info_lingkungan.py

Keluaran: reports_v2/lingkungan_eksperimen.txt
"""
import importlib.metadata as md
import os
import platform
import subprocess
import sys

from common import DEFAULT_TESSERACT, REPORTS_V2


def ps(cmd: str) -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"(gagal: {exc})"


def version(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "(tidak terpasang)"


def main():
    lines = []
    add = lines.append
    add("=== PERANGKAT KERAS ===")
    add("CPU            : " + ps("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"))
    add("Core fisik     : " + ps("(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"))
    add(f"Thread logis   : {os.cpu_count()}")
    add("Clock maks MHz : " + ps("(Get-CimInstance Win32_Processor | Select-Object -First 1).MaxClockSpeed"))
    ram = ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)")
    add(f"RAM (GB)       : {ram}")
    add("GPU            : " + ps("(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '"))
    add("")
    add("=== PERANGKAT LUNAK ===")
    add(f"OS             : {platform.platform()}")
    add(f"Python         : {sys.version.split()[0]}")
    for pkg in ("pytesseract", "paddleocr", "paddlepaddle", "opencv-python", "pillow",
                "pandas", "numpy", "rapidfuzz", "jiwer"):
        add(f"{pkg:<15}: {version(pkg)}")
    exe = DEFAULT_TESSERACT if DEFAULT_TESSERACT.is_file() else "tesseract"
    try:
        v = subprocess.run([str(exe), "--version"], capture_output=True, text=True).stdout.splitlines()
        add("Tesseract      : " + (v[0] if v else "?"))
        langs = subprocess.run([str(exe), "--list-langs"], capture_output=True, text=True).stdout.splitlines()
        add("Bahasa tessdata: " + ", ".join(x.strip() for x in langs[1:] if x.strip()))
    except Exception as exc:  # noqa: BLE001
        add(f"Tesseract      : (tidak ditemukan: {exc})")
    text = "\n".join(lines)
    REPORTS_V2.mkdir(parents=True, exist_ok=True)
    out = REPORTS_V2 / "lingkungan_eksperimen.txt"
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print("\nTersimpan:", out)


if __name__ == "__main__":
    main()
