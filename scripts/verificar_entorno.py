"""CLI first-run environment verifier for KRONOS STUDIO community installs.

Run with:
    py -3 scripts/verificar_entorno.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import get_settings
from backend.core.env_doctor import run_environment_doctor


def main() -> int:
    settings = get_settings()
    report = run_environment_doctor(settings, check_services=True)
    icons = {"ok": "[OK]   ", "warn": "[AVISO]", "missing": "[FALTA]"}
    print("=== KRONOS STUDIO — Verificador de Entorno ===")
    for item in report["checks"]:
        tag = icons.get(item["status"], "[INFO] ")
        print(f"{tag} {item['label']}: {item['detail']}")
        if item["fix_hint"]:
            print(f"        -> {item['fix_hint']}")
    print("----------------------------------------------")
    print(report["summary"])
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
