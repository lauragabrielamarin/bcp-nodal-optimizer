"""
main.py — Punto de entrada del Optimizador Nodal BCP (extra-heavy oil field)

Uso:
    python main.py                      # abre la aplicación con la base de datos nodal_bcp.db de esta carpeta
    python main.py --db otra_base.db    # usa otra base de datos
    python main.py --verificar          # solo comprueba que estén instaladas las librerías

Instalación (una sola vez, en la terminal de VS Code):
    pip install pandas numpy scipy openpyxl customtkinter matplotlib
"""
from __future__ import annotations

import argparse
import importlib
import sys
import traceback
from datetime import datetime
from pathlib import Path

CARPETA = Path(__file__).resolve().parent
if str(CARPETA) not in sys.path:
    sys.path.insert(0, str(CARPETA))

DEPENDENCIAS = [("pandas", "pandas"), ("numpy", "numpy"), ("scipy", "scipy"), ("openpyxl", "openpyxl"),
                ("customtkinter", "customtkinter"), ("matplotlib", "matplotlib"), ("tkinter", "(viene con Python; en Linux: sudo apt install python3-tk)")]
MODULOS = ["auditoria_log", "base_datos", "ingesta_datos", "motor_pvt", "motor_nodal", "calibracion_fc", "optimizador_vfd", "app_gui"]


def verificar() -> list[str]:
    faltan = []
    for mod, pip_name in DEPENDENCIAS:
        try:
            importlib.import_module(mod)
        except ImportError:
            faltan.append(f"  - {mod}   →   pip install {pip_name}" if mod != "tkinter" else f"  - tkinter   →   {pip_name}")
    for m in MODULOS:
        if not (CARPETA / f"{m}.py").exists():
            faltan.append(f"  - falta el archivo {m}.py en {CARPETA}")
    return faltan


def registrar_error(texto: str) -> Path:
    ruta = CARPETA / "error_log.txt"
    with open(ruta, "a", encoding="utf-8") as f:
        f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} =====\n{texto}\n")
    return ruta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Optimizador Nodal BCP — extra-heavy oil field")
    ap.add_argument("--db", default=None, help="ruta de la base de datos SQLite (por defecto nodal_bcp.db junto a este archivo)")
    ap.add_argument("--verificar", action="store_true", help="solo comprobar dependencias")
    a = ap.parse_args(argv)
    faltan = verificar()
    if faltan:
        print("No se puede iniciar. Falta lo siguiente:\n" + "\n".join(faltan))
        return 1
    if a.verificar:
        print("Todo en orden: librerías y módulos presentes.")
        return 0
    try:
        from app_gui import App
        app = App(a.db)
        app.mainloop()
        return 0
    except Exception:
        txt = traceback.format_exc()
        ruta = registrar_error(txt)
        print(txt)
        print(f"\nSe guardó el detalle en: {ruta}\nEnvíeme ese archivo para corregirlo.")
        try:
            import tkinter
            from tkinter import messagebox
            r = tkinter.Tk()
            r.withdraw()
            messagebox.showerror("Error al iniciar", f"{txt.splitlines()[-1]}\n\nDetalle guardado en:\n{ruta}")
        except Exception:
            pass
        return 2


if __name__ == "__main__":
    sys.exit(main())
