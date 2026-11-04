#!/usr/bin/env python3
"""print_versions.py -- versions and hardware for the Methods "Software" paragraph.

Run it with the same interpreter (or conda/venv environment) that produced each result:
  python print_versions.py                         # current environment
  /path/to/env/bin/python print_versions.py        # another environment
  python print_versions.py --json env_cifar.json   # also save the record

If the CIFAR-10 run and the codeword-level runs used different environments, run it in both and
compare with the two version sets stated in Methods.
"""
import argparse
import importlib
import json
import os
import platform
import sys

PKGS = ["numpy", "scipy", "pandas", "skimage", "matplotlib", "PIL", "qiskit", "qiskit_aer"]


def version(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "installed, no __version__")
    except Exception:
        return "not installed"


def cpu():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def mem_gb():
    try:
        with open("/proc/meminfo") as f:
            return round(int(f.readline().split()[1]) / 2 ** 20, 1)
    except (OSError, ValueError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rec = {"python": sys.version.split()[0], "executable": sys.executable,
           "os": platform.platform(), "cpu": cpu(), "cores": os.cpu_count(), "memory_GB": mem_gb()}
    rec.update({p: version(p) for p in PKGS})
    w = max(map(len, rec))
    for k, v in rec.items():
        print(f"{k:<{w}}  {v}")
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
        print("saved", a.json)


if __name__ == "__main__":
    main()
