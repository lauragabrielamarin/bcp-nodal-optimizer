"""
verificar_calculos.py — Comprobaciones independientes de los cálculos del Optimizador Nodal BCP.

Cada comprobación imprime  [OK]  [FALLA]  o  [NO EVALUADO]  con el valor esperado y el obtenido.

  python verificar_calculos.py                  # Parte A: pruebas físicas y matemáticas (no necesita librerías extra)
  python verificar_calculos.py --db nodal_bcp.db   # + Parte C: coherencia aritmética de cada pozo de su base de datos
  python verificar_calculos.py --explorar       # lista las funciones de petróleo de las librerías externas instaladas
  python verificar_calculos.py --comparar       # Parte B: compara nuestras correlaciones con las de librerías externas

Librerías externas opcionales (solo para --explorar / --comparar):  pip install petpropy pyResToolbox petropt
Se guarda un informe en  verificacion_calculos.txt  (para anexarlo al informe de la pasantía).
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import itertools
import pkgutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

CARPETA = Path(__file__).resolve().parent
if str(CARPETA) not in sys.path:
    sys.path.insert(0, str(CARPETA))

import motor_nodal as mn          # noqa: E402
import motor_pvt as mp            # noqa: E402

LINEAS: List[str] = []
FALLOS_IMPORT: List[str] = []
CONTEO = {"OK": 0, "FALLA": 0, "NO EVALUADO": 0}


def reg(estado: str, nombre: str, esperado: Any = "", obtenido: Any = "", nota: str = "") -> None:
    CONTEO[estado] += 1
    def f(v):
        return f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v)
    txt = f"[{estado:<11}] {nombre}"
    if esperado != "" or obtenido != "":
        txt += f"\n               esperado: {f(esperado)}   obtenido: {f(obtenido)}"
    if nota:
        txt += f"\n               {nota}"
    LINEAS.append(txt)
    print(txt)


def comprobar(nombre: str, esperado: float, obtenido: float, tol_rel: float, nota: str = "") -> None:
    ok = bool(np.isfinite(obtenido)) and abs(obtenido - esperado) <= tol_rel * max(abs(esperado), 1e-12)
    reg("OK" if ok else "FALLA", nombre, esperado, obtenido, nota or f"tolerancia {tol_rel * 100:g} %")


def titulo(t: str) -> None:
    s = f"\n=== {t} ==="
    LINEAS.append(s)
    print(s)


# ------------------------------------------------------------------------------------------------
# PARTE A — pruebas que no dependen de librerías externas
# ------------------------------------------------------------------------------------------------
PSI_PA, CC_M3, FTLB_NM, FT_M, BPD_M3S = 6894.757293, 1e-6, 0.7375621493, 0.3048, 0.158987294928 / 86400.0


def parte_a() -> None:
    titulo("A1. Conversiones de unidades (cálculo en SI desde cero)")
    comprobar("Torque hidráulico: ft·lb por (psi·cc/rev)  [constante K_HID]", PSI_PA * CC_M3 / (2 * np.pi) * FTLB_NM, mn.K_HID, 2e-3,
              "T = ΔP·Vrev/(2π) con 1 psi = 6894.76 Pa, 1 cc = 1e-6 m³, 1 N·m = 0.73756 ft·lb")
    comprobar("Gradiente hidrostático del agua [psi/ft por g/cm³]", 1000.0 * 9.80665 * FT_M / PSI_PA, mn.PSI_FT_POR_GCC, 2e-3, "ρ·g·0.3048 / 6894.76")

    titulo("A2. Emulsión agua en crudo (Pal & Rhodes)")
    comprobar("μr con 0 % de agua", 1.0, float(mn.pal_rhodes_relativa(0.0)), 1e-9)
    comprobar("μr en φ = φ100 (la definición pide ≈ 100)", 100.0, float(mn.pal_rhodes_relativa(0.60, 0.60)), 0.03,
              "Comprueba la constante 1.187; el valor de φ100 = 0.60 NO se puede verificar con este script")
    phi = np.linspace(0, 0.55, 12)
    mu = mn.pal_rhodes_relativa(phi, 0.60)
    reg("OK" if np.all(np.diff(mu) > 0) else "FALLA", "μr crece con el corte de agua (monótona)")

    titulo("A3. Mezcla con diluente (Lederer)")
    mu_o, mu_d = 20000.0, 5.0
    r0, _ = mp.mezcla_lederer(mu_o, mu_d, 0.0, 1.0, 0.8)
    comprobar("x = 0 devuelve la viscosidad del crudo", mu_o, float(r0), 1e-9)
    xs = [0.02, 0.05, 0.10, 0.20, 0.30]
    vals = [float(mp.mezcla_lederer(mu_o, mu_d, x, 1.0, 0.8)[0]) for x in xs]
    reg("OK" if all(mu_d < v < mu_o for v in vals) and np.all(np.diff(vals) < 0) else "FALLA",
        "La mezcla queda entre μ diluente y μ crudo y baja al aumentar el diluente", "decreciente", [round(v) for v in vals])
    ln_m = 0.5 * np.log(mu_o) + 0.5 * np.log(mu_d)
    m_a, _ = mp.mezcla_lederer(mu_o, mu_d, 0.5, 1.0, 0.8, alpha=1.0)
    comprobar("Con α = 1 y x = 0.5 resulta la media geométrica", float(np.exp(ln_m)), float(m_a), 1e-9, "caso límite exacto de la ecuación de Lederer")

    titulo("A4. IPR (Vogel / Bendakhlia-Aziz y lineal)")
    ipr1 = mn.IPR("PRUEBA", 0.69, 1.0, 0.0, pr=425.0, pb=544.0)           # P* < Pb: todo bifásico
    comprobar("q(Pwf = P*) = 0", 0.0, float(ipr1.q(425.0)), 1e-6)
    comprobar("qmax = J·P*/(V+(1−V)·n) con P* ≤ Pb", 0.69 * 425.0 / (0.2 + 0.8 * 2.0), ipr1.qmax, 1e-9, "hand calculation: 162.9 BNPD")
    ipr2 = mn.IPR("PRUEBA", 0.69, 1.0, 0.0, pr=1200.0, pb=544.0)          # P* > Pb: lineal + Vogel
    eps = 1e-6
    q_sobre, q_bajo = float(ipr2.q(544.0 + eps)), float(ipr2.q(544.0 - eps))
    comprobar("Continuidad del caudal en Pb", q_sobre, q_bajo, 1e-6)
    d_sobre = (float(ipr2.q(544.0 + 1.0)) - float(ipr2.q(544.0 + 0.0))) / 1.0
    d_bajo = (float(ipr2.q(544.0 - 0.0)) - float(ipr2.q(544.0 - 1.0))) / 1.0
    comprobar("Continuidad de la pendiente en Pb (dq/dPwf)", d_sobre, d_bajo, 0.03, "tolerancia 3 % (derivada numérica)")
    peor = max(abs(ipr2.pwf(float(ipr2.q(p))) - p) for p in (50.0, 200.0, 500.0, 700.0, 1000.0))
    reg("OK" if peor < 0.01 else "FALLA", "La inversa Pwf(q) devuelve el Pwf original", "< 0.01 psi", f"{peor:.2e} psi")

    titulo("A5. Fricción en el anular tubing-cabilla (laminar newtoniano)")
    mu_cp, q_bpd, rho = 5000.0, 150.0, 0.95
    Q, mu = q_bpd * BPD_M3S, mu_cp * 1e-3

    def a_psi_ft(g_pa_m: float) -> float:
        return g_pa_m / PSI_PA * FT_M

    D = 2.992 * 0.0254
    g_prog, _ = mn.gradiente_friccion_anular(mu_cp, rho, q_bpd, 2.992, 1e-200)   # el límite d→0 converge como 1/ln(D/d): hace falta d minúsculo
    hp = a_psi_ft(128 * mu * Q / (np.pi * D ** 4))
    comprobar("Sin cabilla (d→0) coincide con Hagen-Poiseuille 128·μ·Q/(π·D⁴)", hp, float(g_prog), 0.01, "límite d→0 (pozo sin cabilla)")
    d_in = 2.992 * 0.95
    g_prog2, re = mn.gradiente_friccion_anular(mu_cp, rho, q_bpd, 2.992, d_in)
    w, h = np.pi * (D + d_in * 0.0254) / 2, (D - d_in * 0.0254) / 2
    slot = a_psi_ft(12 * mu * Q / (w * h ** 3))
    comprobar("Espacio muy estrecho (d/D = 0.95) coincide con placas paralelas 12·μ·Q/(w·h³)", slot, float(g_prog2), 0.03, "aproximación válida con holgura pequeña")
    reg("OK" if float(re) < 2100 else "FALLA", "El flujo del ejemplo es laminar (Re < 2100)", "< 2100", float(re))

    titulo("A6. Torque viscoso de la cabilla (Couette)")
    rpm, mu_l = 150.0, 5000.0 * 1e-3 * 1.0           # μ·L = 5 Pa·s · 1 m
    t_prog = mn.torque_viscoso_ftlb(mu_l, rpm, 2.992, 1.0)
    r1, r2 = 0.5 * 0.0254, 2.992 * 0.0254 / 2
    omega = 2 * np.pi * rpm / 60
    t_exacto = 4 * np.pi * omega * r1 ** 2 * r2 ** 2 / (r2 ** 2 - r1 ** 2) * mu_l * FTLB_NM
    comprobar("Solución exacta de Couette entre cilindros, desde cero", t_exacto, t_prog, 1e-3)
    r1b, r2b = 1.475 * 0.0254, 1.496 * 0.0254
    tau = mu_l * 0 + 1.0 * omega * r1b / (r2b - r1b)           # τ = μ·ω·R/h con μ = 1 Pa·s
    t_slot = tau * (2 * np.pi * r1b * 1.0) * r1b * FTLB_NM * mu_l
    comprobar("Holgura pequeña: τ·A·R con τ = μ·ω·R/h", t_slot, mn.torque_viscoso_ftlb(mu_l, rpm, 2.992, 2.95), 0.05, "tolerancia 5 % (la aproximación de placas pierde ~2 % con esta holgura)")

    titulo("A7. Correlaciones PVT: coeficientes transcritos (coherencia interna, NO verificación independiente)")
    api, sgg, t, rs = 20.0, 0.7, 150.0, 200.0
    bo_vb = 1 + 4.677e-4 * rs + (t - 60) * (api / sgg) * (1.751e-5 - 1.811e-8 * rs)
    comprobar("Bo Vázquez-Beggs (API ≤ 30) con los coeficientes transcritos", bo_vb, float(mp.bo_vazquez_beggs(rs, sgg, t, api)), 1e-9,
              "Solo detecta errores de tipeo: el código y esta prueba fueron escritos por el mismo autor. La verificación independiente es la Parte B o el libro de texto")
    mu_d = 10 ** (10 ** (3.0324 - 0.02023 * api) * t ** -1.163) - 1
    comprobar("μ muerto Beggs-Robinson con los coeficientes transcritos", mu_d, float(mp.mu_muerto_beggs_robinson(t, api)), 1e-9)
    mu_ob = 10.715 * (rs + 100) ** -0.515 * mu_d ** (5.44 * (rs + 150) ** -0.338)
    comprobar("μ saturado Beggs-Robinson con los coeficientes transcritos", mu_ob, float(mp.mu_saturado_beggs_robinson(mu_d, rs)), 1e-9)
    reg("NO EVALUADO", "Pb y Rs de De Ghetto, López-Castillo-Rojas, TOTAL; Bo López-Castillo-Rojas; Egbogah; Kartoatmodjo",
        nota="Requieren comparar con el artículo original o con una librería (Parte B). El Bo de López-Castillo-Rojas da < 1: ecuación incompleta.")


# ------------------------------------------------------------------------------------------------
# PARTE B — comparación con librerías externas
# ------------------------------------------------------------------------------------------------
LIBRERIAS = ["petpropy", "pyrestoolbox", "petropt", "pvtpy"]
# Qué función nuestra se compara con qué nombre de función externa (palabras que deben aparecer en el nombre)
# (nombre, función nuestra, palabras que debe tener el NOMBRE CORTO de la función externa, palabras de contexto en su ruta, tipo)
PARES: List[Tuple[str, Callable, List[str], List[str], str]] = [
    ("Bo Vázquez-Beggs", mp.bo_vazquez_beggs, ["vazquez"], ["volum", "bo"], "bo"),
    ("Bo TOTAL", mp.bo_total, ["total"], ["volum", "bo"], "bo"),
    ("Rs TOTAL", lambda p, sgg, t, api: mp.rs_total(p, sgg, t, api), ["total"], ["solution", "rs", "gor"], "rs"),
    ("μ muerto Beggs-Robinson", lambda t, api: mp.mu_muerto_beggs_robinson(t, api), ["beggs"], ["dead", "viscos", "mu"], "mud"),
    ("μ muerto Kartoatmodjo", lambda t, api: mp.mu_muerto_kartoatmodjo(t, api), ["kartoatmodjo"], ["dead", "viscos", "mu"], "mud"),
]
# Comparaciones con función externa CONOCIDA (ruta exacta, orden de argumentos en términos de nuestras variables)
EXPLICITOS: List[Tuple[str, Callable, str, Any]] = [
    # petpropy recibe la temperatura en °R (su documentación: "T [oR]"); nosotros usamos °F
    ("Pb TOTAL", lambda rs, sgg, t, api: mp.pb_total(rs, sgg, t, api), "petpropy.oil.bubble_pressure.total",
     lambda v: (v["rs"], v["sgg"], v["t"] + 460.0, v["api"])),
]
# Prioridad de asignación por NOMBRE de parámetro externo: primero «api», luego «rs», luego gas, luego temperatura
ALIAS = [("api", ("api",)), ("rs", ("rs", "rsb", "r_sb", "gor", "solution")), ("sgg", ("sg", "gamma", "gas", "yg", "gg")),
         ("t", ("t", "temp", "tem", "temperature")), ("p", ("p", "pres", "press", "pressure"))]


def _modulos(lib: str):
    try:
        m = importlib.import_module(lib)
    except ImportError:
        return None, []
    mods = [m]
    if hasattr(m, "__path__"):
        for info in pkgutil.walk_packages(m.__path__, lib + "."):
            try:
                mods.append(importlib.import_module(info.name))
            except Exception as e:
                FALLOS_IMPORT.append(f"{info.name}: {type(e).__name__}")
    return m, mods


def _funciones(lib: str) -> List[Tuple[str, Callable]]:
    _, mods = _modulos(lib)
    out = []
    for mod in mods:
        for nombre, obj in inspect.getmembers(mod, inspect.isfunction):
            if obj.__module__.startswith(lib):
                out.append((f"{mod.__name__}.{nombre}", obj))
    return out


def explorar() -> None:
    """Lista TODAS las funciones de petpropy y petropt, y las de petróleo de pyrestoolbox; avisa de los módulos que no se pudieron importar."""
    hallado = False
    for lib in LIBRERIAS:
        m, _ = _modulos(lib)
        if m is None:
            print(f"- {lib}: no instalada  (pip install {lib})")
            continue
        hallado = True
        fns = _funciones(lib)
        if lib == "pyrestoolbox":
            fns = [(n, f) for n, f in fns if ".oil." in n + "." and not n.split(".")[-1].startswith("_")]
        print(f"\n## {lib}  ({len(fns)} funciones mostradas)")
        for nombre, f in fns:
            if nombre.split(".")[-1].startswith("_"):
                continue
            try:
                print(f"  {nombre}{inspect.signature(f)}")
            except (TypeError, ValueError):
                print(f"  {nombre}(...)")
    try:
        cl = importlib.import_module("pyrestoolbox.classes")
        print("\n## pyrestoolbox: métodos disponibles (enumeraciones)")
        for nombre in ("rs_method", "pb_method", "bo_method", "deno_method", "uo_method", "co_method"):
            en = getattr(cl, nombre, None) or getattr(getattr(cl, "classes", None), nombre, None)
            if en is not None:
                print(f"  {nombre}: " + ", ".join(m.name for m in en))
    except Exception:
        pass
    if FALLOS_IMPORT:
        print("\nMódulos que NO se pudieron importar (pueden contener más funciones):")
        for x in FALLOS_IMPORT:
            print("  -", x)
    if not hallado:
        print("\nNinguna librería instalada. Ejecute:  pip install petpropy pyResToolbox petropt")


def _llamar(f: Callable, valores: Dict[str, float]) -> Optional[float]:
    """Llama a f asignando por NOMBRE de parámetro (api, rs, gas, temperatura, presión). Devuelve None si no puede mapear."""
    sig = inspect.signature(f)
    args = []
    for nombre, prm in sig.parameters.items():
        if prm.kind in (prm.KEYWORD_ONLY, prm.VAR_KEYWORD, prm.VAR_POSITIONAL):
            continue
        n = nombre.lower()
        trozos = set(n.split("_")) | {n}
        asignado = None
        for clave, alias in ALIAS:
            if clave in valores and any(a in trozos for a in alias):
                asignado = valores[clave]
                break
        if asignado is None:
            if prm.default is not inspect._empty:
                continue
            return None
        args.append(asignado)
    try:
        return float(np.asarray(f(*args), float).ravel()[0])
    except Exception:
        return None


REJILLA = [dict(api=a, sgg=g, t=t, rs=r, p=r) for a, g, t, r in itertools.product((8.0, 12.0, 20.0, 30.0), (0.58, 0.75), (115.0, 150.0, 200.0), (54.0, 150.0, 400.0))]


def _resolver(ruta: str) -> Optional[Callable]:
    partes = ruta.split(".")
    for k in range(len(partes) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(partes[:k]))
        except Exception:
            continue
        for a in partes[k:]:
            obj = getattr(obj, a, None)
            if obj is None:
                return None
        return obj
    return None


def _diferencia(nombre: str, nuestra: Callable, ext: Callable, ext_nombre: str, orden: Any = None) -> None:
    """Compara nuestra función con la externa sobre la rejilla; informa por separado API ≤ 10 (su crudo, 8.1 °API) y API > 10."""
    grupos: Dict[str, List[float]] = {"API ≤ 10": [], "API > 10": []}
    for v in REJILLA:
        if orden is not None:
            try:
                e = float(np.asarray(ext(*orden(v)), float).ravel()[0])
            except Exception as ex:
                reg("NO EVALUADO", f"{nombre}  vs  {ext_nombre}", nota=f"la función externa falló: {type(ex).__name__}: {ex}")
                return
        else:
            e = _llamar(ext, v)
            if e is None:
                reg("NO EVALUADO", f"{nombre}  vs  {ext_nombre}", nota=f"no se pudo mapear {inspect.signature(ext)}: envíe esta línea para ajustar el adaptador")
                return
        try:
            propia = float(np.asarray(nuestra(*[v[k] for k in inspect.getfullargspec(nuestra).args]), float).ravel()[0])
        except Exception as ex:
            reg("NO EVALUADO", f"{nombre}  vs  {ext_nombre}", nota=f"nuestra función falló: {ex}")
            return
        grupos["API ≤ 10" if v["api"] <= 10 else "API > 10"].append(abs(e - propia) / max(abs(propia), 1e-9))
    for g, difs in grupos.items():
        if difs:
            mx = max(difs) * 100
            reg("OK" if mx < 1.0 else "FALLA", f"{nombre}  vs  {ext_nombre}  [{g}]", "diferencia < 1 %", f"máx. {mx:.2f} % (media {np.mean(difs) * 100:.2f} %)",
                "Una diferencia grande puede ser de UNIDADES o de que la correlación usa coeficientes distintos por rango de °API; revise la documentación de la función." if mx >= 1 else "")


def comparar() -> None:
    titulo("B. Comparación con librerías externas (API 8–30, γg 0.58–0.75, T 115–200 °F, Rs 54–400 scf/STB)")
    libres = {lib: _funciones(lib) for lib in LIBRERIAS if _modulos(lib)[0] is not None}
    if not libres:
        reg("NO EVALUADO", "No hay librerías externas instaladas", nota="pip install petpropy pyResToolbox petropt   y vuelva a ejecutar con --comparar")
        return
    for nombre, nuestra, ruta, orden in EXPLICITOS:
        f = _resolver(ruta)
        if f is None:
            reg("NO EVALUADO", f"{nombre}  vs  {ruta}", nota="esa función no existe en la versión instalada (use --explorar)")
        else:
            _diferencia(nombre, nuestra, f, ruta, orden)
    for nombre, nuestra, metodo, contexto, clave in PARES:
        cand = []
        for lib, fns in libres.items():
            for n, f in fns:
                corto, resto = n.split(".")[-1].lower(), ".".join(n.split(".")[:-1]).lower()
                if all(w in corto for w in metodo) and any(c in resto or c in corto for c in contexto):
                    cand.append((n, f))
        if not cand:
            reg("NO EVALUADO", nombre, nota="ninguna librería instalada tiene una función con ese método y esa propiedad (use --explorar)")
        for n, f in cand[:3]:
            _diferencia(nombre, nuestra, f, n)


# ------------------------------------------------------------------------------------------------
# PARTE C — coherencia aritmética de cada pozo de la base de datos
# ------------------------------------------------------------------------------------------------
def parte_c(ruta_db: str) -> None:
    from auditoria_log import Bitacora
    from base_datos import BaseDatos
    from calibracion_fc import CalibradorFc
    titulo(f"C. Coherencia aritmética por pozo ({ruta_db})")
    if not Path(ruta_db).exists():
        reg("NO EVALUADO", "No existe la base de datos", nota=ruta_db)
        return
    bit = Bitacora()
    db = BaseDatos(ruta_db, bit)
    cal = CalibradorFc(db, bit)
    d = db.listar_pozos()
    for pz in (list(d["id_pozo"]) if len(d) else []):
        try:
            pozo, fcr = cal.pozo_calibrado(pz)
            par = pozo.par
            if not par.rpm_actual:
                reg("NO EVALUADO", f"{pz}: sin RPM actuales")
                continue
            s = pozo.simular(par.rpm_actual)
        except Exception as e:
            reg("NO EVALUADO", f"{pz}: no se pudo calcular", nota=f"{type(e).__name__}: {e}")
            continue
        if s.get("agota_yacimiento"):
            reg("FALLA", f"{pz}: DATOS INCOHERENTES — la producción pedida supera el caudal máximo de la IPR (Pwf = 0)", nota="No es un error de aritmética: revise IP del Cierre, presión estática y Fc de este pozo")
            continue
        wor = par.bsw / (1 - par.bsw)
        comprobar(f"{pz}: caudal de bomba = Fc·cap·RPM", s["fc"] * par.cap_bpd_rpm * par.rpm_actual, s["q_bomba_bpd"], 1e-6)
        comprobar(f"{pz}: Qo = (q bomba − qdil)/(Bo + WOR)", (s["q_bomba_bpd"] - s["qdil_bpd"]) / (s["bo"] + wor), s["qo_bnpd"], 1e-3)
        comprobar(f"{pz}: Pdescarga = Pwh + fricción + hidrostática", par.pwh + s["dp_friccion_psi"] + s["dp_hidrostatica_psi"], s["p_descarga_psi"], 1e-6)
        comprobar(f"{pz}: ΔP bomba = Pdescarga − PIP", s["p_descarga_psi"] - s["pip_psi"], s["dp_bomba_psi"], 1e-6)
        comprobar(f"{pz}: torque hidráulico = ΔP·Vrev·K/η", max(s["dp_bomba_psi"], 0) * par.vrev_cc * mn.K_HID / pozo.eta, s["torque_hidraulico"], 1e-6)
        comprobar(f"{pz}: Qo del modelo satisface la IPR (q(Pwf) = Qo)", s["qo_bnpd"], float(pozo.ipr.q(s["pwf_psi"])), 2e-3)


def mostrar_fuente(ruta: str) -> None:
    """Imprime la documentación y el código fuente de una función externa, y su valor frente al nuestro en un punto de ejemplo."""
    f = _resolver(ruta)
    if f is None:
        print(f"No se encontró {ruta}. Use --explorar para ver los nombres.")
        return
    print(f"## {ruta}{inspect.signature(f)}\n")
    print("DOCUMENTACIÓN:\n" + (inspect.getdoc(f) or "(sin documentación)"))
    try:
        print("\nCÓDIGO FUENTE:\n" + inspect.getsource(f))
    except (OSError, TypeError):
        print("\n(no se pudo leer el código fuente)")
    punto = dict(api=8.1, sgg=0.58, t=115.0, rs=54.0, p=544.0)
    e = _llamar(f, punto)
    print("AVISO: la función externa pudo recibir la temperatura en °F; lea en su documentación si espera °R o °F (petpropy usa °R).")
    print(f"\nPUNTO DE EJEMPLO (API 8.1, γg 0.58, T 115 °F, Rs 54 scf/STB): externa = {e}")
    for nombre, nuestra, *_ in [(n, fn, 0) for n, fn, *_ in EXPLICITOS if n.startswith("Pb TOTAL")]:
        propia = float(nuestra(54.0, 0.58, 115.0, 8.1))
        print(f"  nuestra ({nombre}) = {propia:.4f}" + (f"   cociente externa/nuestra = {e / propia:.4f}" if e else ""))


# ------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verificación independiente de los cálculos")
    ap.add_argument("--db", default=None, help="base de datos para la Parte C")
    ap.add_argument("--explorar", action="store_true")
    ap.add_argument("--comparar", action="store_true")
    ap.add_argument("--fuente", default=None, metavar="RUTA",
                    help="muestra el código y la documentación de una función externa, p. ej. petpropy.oil.bubble_pressure.total")
    a = ap.parse_args(argv)
    if a.fuente:
        mostrar_fuente(a.fuente)
        return 0
    if a.explorar:
        explorar()
        return 0
    LINEAS.append(f"VERIFICACIÓN DE CÁLCULOS — {datetime.now():%Y-%m-%d %H:%M}")
    parte_a()
    if a.comparar:
        comparar()
    if a.db:
        parte_c(a.db)
    resumen = f"\nRESUMEN: {CONTEO['OK']} OK · {CONTEO['FALLA']} FALLA · {CONTEO['NO EVALUADO']} NO EVALUADO"
    print(resumen)
    LINEAS.append(resumen)
    (CARPETA / "verificacion_calculos.txt").write_text("\n".join(LINEAS) + "\n", encoding="utf-8")
    print("Informe guardado en verificacion_calculos.txt")
    return 1 if CONTEO["FALLA"] else 0


if __name__ == "__main__":
    sys.exit(main())
