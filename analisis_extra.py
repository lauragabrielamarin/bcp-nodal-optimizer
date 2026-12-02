# -*- coding: utf-8 -*-
"""
analisis_extra.py
=================
Cálculos y gráficos adicionales que NO dependen de ninguna ventana (se prueban solos y los usan la interfaz y el informe PDF):

  1. `curvas_nodales`  → oferta (IPR) y demanda (VLP) en la succión/descarga de la bomba, con el límite de ΔP del estator.
  2. `dibujar_nodal`   → gráfico nodal de Matplotlib (oferta vs demanda, puntos de operación, zona factible).
  3. `Hover`           → etiqueta emergente al pasar el cursor sobre las curvas (interactivo; el zoom/desplazamiento/exportar
                         los da la barra de herramientas de Matplotlib en la interfaz).
  4. `sensibilidad`    → qué variables operables EN CAMPO cambian más el Qo (variador, bomba, cabezal, diluente), con ranking.
  5. `dibujar_tornado` → diagrama de tornado del ranking.

CÓMO SE LEE EL GRÁFICO NODAL (nodo en la bomba)
  OFERTA   = presión que el yacimiento deja disponible en la succión de la bomba para cada Qo (IPR menos la columna hasta la bomba).
  DEMANDA  = presión que hay que vencer en la descarga de la bomba para llevar ese caudal a superficie (VLP: Pwh + fricción + hidrostática).
  La bomba (desplazamiento positivo) fija el caudal con las RPM: q = Fc·cap·RPM. En ese Qo la distancia vertical entre la demanda
  y la oferta es el ΔP que la bomba debe dar. La curva «límite de la bomba» es la demanda menos el ΔP máximo del estator:
  mientras la oferta quede POR ENCIMA de esa curva, la bomba puede con el caudal; donde la cruza está el Qo máximo que permite el estator.

SENSIBILIDAD (qué se mueve y qué se mide)
  Se cambia cada variable ±X % (por defecto 10 %) con las demás fijas y se mide:
    A) Qo a las condiciones actuales (RPM actual fijas)                         → efecto inmediato de mover esa perilla.
    B) Qo máximo seguro tras volver a optimizar las RPM con los candados        → cuánto potencial gana o pierde el pozo.
  Se rankean por B (diferencia entre +X % y −X %). Solo entran variables que se pueden cambiar sin tocar el yacimiento ni el
  fluido: variador, características de la bomba, presión de cabezal y diluente.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from motor_nodal import PSI_FT_POR_GCC, ModeloFluido, cfg
from optimizador_vfd import OptimizadorVFD

COL = dict(oferta="#1565c0", demanda="#c62828", limite="#6a1b9a", actual="#ef6c00", optimo="#2e7d32", prueba="#00838f",
           ok="#2e7d32", mal="#c62828", gris="#757575")


# =====================================================================================
# 1. CURVAS NODALES
# =====================================================================================
def curvas_nodales(pozo, n: int = 45) -> pd.DataFrame:
    """
    Para una malla de Qo (BNPD) entre ~1 % y 98.5 % del Qo máx. de la IPR devuelve oferta y demanda en la bomba.
    Columnas: qo, q_bomba, rpm_eq, hz_eq, pwf, pip, p_desc, dp_req, pip_lim (PIP mínima para no pasar el ΔP máx. del estator).
    """
    ipr, par, perfil = pozo.ipr, pozo.par, pozo.perfil
    qmax = ipr.qmax
    qs = np.linspace(0.01 * qmax, 0.985 * qmax, int(n))
    fw = par.bsw
    wor = fw / (1 - fw) if fw < 1 else 0.0
    fondo = par.inyeccion == "FONDO" and par.qdil > 0
    qd = par.qdil if fondo else 0.0
    filas = []
    for qo in qs:
        bo = float(perfil.bo_b)
        pwf = pip = 0.0
        for _ in range(3):
            pwf = ipr.pwf(float(qo))
            if not np.isfinite(pwf):
                pwf = 0.0
            rho = (1 - fw) * float(perfil.rho_oil(max(pwf, 1.0), par.tyac)) + fw * par.sgw
            pip = pwf - rho * PSI_FT_POR_GCC * (par.tvd_arena - par.tvd_bomba)
            bo = float(perfil.bo(max(pip, 1.0), par.tyac))
        q_pump = float(qo) * (bo + wor) + qd
        v = pozo.vlp(q_pump, float(qo), float(qo) * wor, qd)
        rpm_eq = q_pump / (pozo.fc * par.cap_bpd_rpm) if pozo.fc * par.cap_bpd_rpm > 0 else np.nan
        filas.append(dict(qo=float(qo), q_bomba=q_pump, rpm_eq=rpm_eq, hz_eq=rpm_eq * pozo.hz_por_rpm, pwf=pwf, pip=pip,
                          p_desc=v.p_descarga, dp_req=v.p_descarga - pip,
                          pip_lim=(v.p_descarga - par.dp_max_bomba) if par.dp_max_bomba else np.nan))
    return pd.DataFrame(filas)


def qo_limite_dp(df: pd.DataFrame) -> Optional[float]:
    """Qo en que la oferta cruza el límite de la bomba (ΔP requerido = ΔP máx. del estator). None si no cruza o no hay límite."""
    if df is None or df.empty or df["pip_lim"].isna().all():
        return None
    d = (df["pip"] - df["pip_lim"]).to_numpy()
    if d[0] < 0:
        return float(df["qo"].iloc[0])           # ya con el menor caudal la bomba no alcanza
    idx = np.where(d < 0)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    x0, x1, y0, y1 = df["qo"].iloc[i - 1], df["qo"].iloc[i], d[i - 1], d[i]
    return float(x0 + (x1 - x0) * y0 / (y0 - y1))


def dibujar_nodal(fig, df: pd.DataFrame, par, refs: Optional[List[Tuple[str, Dict[str, Any], str, str]]] = None,
                  y: str = "PIP", mostrar: Optional[Dict[str, bool]] = None, titulo: Optional[str] = None):
    """
    Dibuja el nodal en `fig` (se limpia antes). `refs` = [(etiqueta, sim, color, marcador)] puntos de operación (actual, óptimo, prueba).
    `y` = 'PIP' (succión de la bomba) o 'Pwf' (fondo, frente a la arena). `mostrar` activa/desactiva curvas.
    Devuelve las series dibujadas [(etiqueta, x, y)] para el hover.
    """
    mostrar = {"oferta": True, "demanda": True, "limite": True, "zona": True, "dp": True, **(mostrar or {})}
    fig.clear()
    ax = fig.add_subplot(111)
    series: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if df is None or df.empty:
        ax.text(0.5, 0.5, "Sin datos para el nodal", ha="center", transform=ax.transAxes)
        return series
    off = (df["pwf"] - df["pip"]).to_numpy() if y == "Pwf" else np.zeros(len(df))      # PIP → Pwf (columna hasta la arena)
    x = df["qo"].to_numpy()
    ys_of = df["pwf"].to_numpy() if y == "Pwf" else df["pip"].to_numpy()
    ys_de = df["p_desc"].to_numpy() + off
    if mostrar["oferta"]:
        ax.plot(x, ys_of, color=COL["oferta"], lw=2.2, label=f"OFERTA: yacimiento ({y} disponible)")
        series.append(("Oferta (IPR)", x, ys_of))
    if mostrar["demanda"]:
        ax.plot(x, ys_de, color=COL["demanda"], lw=2.2, label="DEMANDA: presión de descarga a vencer (VLP)")
        series.append(("Demanda (VLP)", x, ys_de))
    lim = None
    if par.dp_max_bomba and mostrar["limite"]:
        lim = df["pip_lim"].to_numpy() + off
        ax.plot(x, lim, color=COL["limite"], lw=1.6, ls="--", label=f"Límite de la bomba (ΔP máx. {par.dp_max_bomba:.0f} psi)")
        series.append(("Límite ΔP bomba", x, lim))
        if mostrar["zona"]:
            ok = ys_of >= lim
            ax.fill_between(x, ys_of, lim, where=ok, color="#c8e6c9", alpha=.55, label="zona que la bomba puede mover")
            qlim = qo_limite_dp(df)
            if qlim is not None:
                ax.axvline(qlim, color=COL["limite"], ls=":", lw=1)
                ax.text(qlim, 0, f" Qo máx. por ΔP ≈ {qlim:.0f}", rotation=90, va="bottom", fontsize=7, color=COL["limite"])
    ax.axhline(par.p_est, color="grey", ls=":", lw=1)
    ax.text(0, par.p_est, " P* (presión estática)", va="bottom", fontsize=7, color="grey")
    for etiqueta, s, color, marca in (refs or []):
        if not s:
            continue
        o = (s["pwf_psi"] - s["pip_psi"]) if y == "Pwf" else 0.0
        ysup = s["pwf_psi"] if y == "Pwf" else s["pip_psi"]
        yde = s["p_descarga_psi"] + o
        ax.plot([s["qo_bnpd"]] * 2, [ysup, yde], color=color, lw=1.2, alpha=.8)
        ax.plot(s["qo_bnpd"], ysup, marca, color=color, ms=10, label=f"{etiqueta}: {s['rpm']:.0f} RPM · Qo {s['qo_bnpd']:.0f} · ΔP {s['dp_bomba_psi']:.0f} psi")
        ax.plot(s["qo_bnpd"], yde, marca, color=color, ms=10, mfc="white")
        if mostrar["dp"]:
            ax.annotate(f"ΔP {s['dp_bomba_psi']:.0f}", (s["qo_bnpd"], 0.5 * (ysup + yde)), xytext=(5, 0), textcoords="offset points",
                        fontsize=7, color=color)
        series.append((f"{etiqueta} · succión", np.array([s["qo_bnpd"]]), np.array([ysup])))
        series.append((f"{etiqueta} · descarga", np.array([s["qo_bnpd"]]), np.array([yde])))
    topo = float(max(np.nanmax(ys_de), np.nanmax(ys_of), par.p_est))
    ax.set_ylim(min(0.0, float(np.nanmin(ys_of))), topo * 1.08)         # el límite de la bomba puede ser muy negativo: no debe estirar el eje
    ax.set_xlabel("Qo de petróleo (BNPD)")
    ax.set_ylabel(f"Presión ({'PIP, succión de la bomba' if y == 'PIP' else 'Pwf, frente a la arena'}) (psi)")
    ax.set_title(titulo or "Análisis nodal en la bomba: oferta vs demanda", fontsize=10)
    ax.grid(alpha=.3)
    ax.set_xlim(left=0)
    ax.legend(fontsize=7, loc="best")
    if df["rpm_eq"].notna().all() and len(df) > 2:                       # eje superior: RPM equivalentes
        try:
            xs, rp = df["qo"].to_numpy(), df["rpm_eq"].to_numpy()
            sec = ax.secondary_xaxis("top", functions=(lambda q: np.interp(q, xs, rp), lambda r: np.interp(r, rp, xs)))
            sec.set_xlabel("RPM equivalentes (Fc·cap·RPM)", fontsize=8)
            sec.tick_params(labelsize=7)
        except Exception:
            pass
    return series


class Hover:
    """Etiqueta emergente con el valor de la curva más cercana al cursor (se conecta a un FigureCanvas de Matplotlib)."""

    def __init__(self, fig, series: List[Tuple[str, np.ndarray, np.ndarray]], radio_px: float = 14.0):
        self.fig, self.series, self.radio = fig, series, radio_px
        self.ax = fig.axes[0] if fig.axes else None
        self.nota = None
        self.cid = None
        if self.ax is not None:
            self.nota = self.ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords="offset points", fontsize=8,
                                         bbox=dict(boxstyle="round", fc="#fffde7", ec="#9e9e9e"), arrowprops=dict(arrowstyle="->"))
            self.nota.set_visible(False)

    def conectar(self, canvas):
        self.cid = canvas.mpl_connect("motion_notify_event", self.mover)
        return self

    def mover(self, ev) -> Optional[str]:
        if self.ax is None or ev.inaxes is not self.ax or ev.x is None:
            if self.nota is not None and self.nota.get_visible():
                self.nota.set_visible(False)
                self.fig.canvas.draw_idle()
            return None
        mejor, texto = self.radio, None
        for etiqueta, xs, ys in self.series:
            if len(xs) == 0:
                continue
            p = self.ax.transData.transform(np.column_stack([xs, ys]))
            d = np.hypot(p[:, 0] - ev.x, p[:, 1] - ev.y)
            i = int(np.argmin(d))
            if d[i] < mejor:
                mejor, texto = d[i], (etiqueta, float(xs[i]), float(ys[i]))
        if texto is None:
            if self.nota.get_visible():
                self.nota.set_visible(False)
                self.fig.canvas.draw_idle()
            return None
        etiqueta, qx, py = texto
        self.nota.xy = (qx, py)
        self.nota.set_text(f"{etiqueta}\nQo = {qx:.0f} BNPD\nP = {py:.0f} psi")
        self.nota.set_visible(True)
        self.fig.canvas.draw_idle()
        return etiqueta


# =====================================================================================
# 4. SENSIBILIDAD
# =====================================================================================
@dataclass
class ResultadoSensibilidad:
    id_pozo: str
    d: float
    qo_act_base: Optional[float] = None
    qo_max_base: Optional[float] = None
    rpm_opt_base: Optional[float] = None
    limitante_base: Optional[str] = None
    tabla: pd.DataFrame = field(default_factory=pd.DataFrame)
    notas: List[str] = field(default_factory=list)


# (clave, nombre, grupo, unidad)
VARIABLES = [
    ("RPM", "RPM de operación (velocidad del variador)", "Variador", "RPM"),
    ("FREQ_MAX", "Frecuencia máxima permitida del VFD", "Variador", "Hz"),
    ("RPM_HZ", "Relación RPM/Hz (caja reductora o poleas)", "Variador", "RPM/Hz"),
    ("CAP", "Desplazamiento de la bomba (modelo de bomba)", "Bomba", "bpd/rpm"),
    ("FC", "Eficiencia volumétrica Fc (desgaste / holgura rotor-estator)", "Bomba", "fracción"),
    ("DPMAX", "ΔP máximo del estator", "Bomba", "psi"),
    ("TQMAX", "Torque máximo admisible (cabillas y bomba)", "Bomba", "ft·lb"),
    ("PWH", "Presión de cabezal (choke / línea)", "Superficie", "psi"),
    ("QDIL", "Caudal de diluente inyectado", "Fluido operable", "bpd"),
    ("API_DIL", "Calidad del diluente (°API)", "Fluido operable", "°API"),
]


def _clon(pozo, **cambios):
    p2 = copy.copy(pozo)
    p2.par = dataclasses.replace(pozo.par, **cambios)
    return p2


def _variante(clave: str, d: float, pozo, opt: OptimizadorVFD) -> Optional[Tuple[Any, Dict[str, float], float, float, bool]]:
    """(pozo modificado, sustituciones de config, valor base, valor nuevo, solo_qo_act). None si la variable no aplica a este pozo."""
    par = pozo.par
    f = 1.0 + d
    ov: Dict[str, float] = {}
    if clave == "RPM":
        if not par.rpm_actual:
            return None
        return pozo, ov, par.rpm_actual, par.rpm_actual * f, True
    if clave == "FREQ_MAX":
        base = opt._p("freq_max_hz")
        ov["freq_max_hz"] = base * f
        return pozo, ov, base, base * f, False
    if clave == "RPM_HZ":
        base = opt._p("rpm_por_hz")
        ov["rpm_por_hz"] = base * f
        p2 = copy.copy(pozo)
        p2.hz_por_rpm = 1.0 / (base * f)
        return p2, ov, base, base * f, False
    if clave == "CAP":
        return _clon(pozo, cap_bpd_rpm=par.cap_bpd_rpm * f, vrev_cc=par.vrev_cc * f), ov, par.cap_bpd_rpm, par.cap_bpd_rpm * f, False
    if clave == "FC":
        p2 = copy.copy(pozo)
        p2.fc = min(pozo.fc * f, 1.0)
        return p2, ov, pozo.fc, p2.fc, False
    if clave == "DPMAX":
        if not par.dp_max_bomba:
            return None
        return _clon(pozo, dp_max_bomba=par.dp_max_bomba * f), ov, par.dp_max_bomba, par.dp_max_bomba * f, False
    if clave == "TQMAX":
        if not (par.torque_max_cabilla or par.torque_max_bomba):
            return None
        base = min(x for x in (par.torque_max_cabilla, par.torque_max_bomba) if x)
        return (_clon(pozo, torque_max_cabilla=(par.torque_max_cabilla * f if par.torque_max_cabilla else None),
                      torque_max_bomba=(par.torque_max_bomba * f if par.torque_max_bomba else None)), ov, base, base * f, False)
    if clave == "PWH":
        return _clon(pozo, pwh=par.pwh * f), ov, par.pwh, par.pwh * f, False
    if clave == "QDIL":
        if not par.qdil or par.qdil <= 0:
            return None
        return _clon(pozo, qdil=par.qdil * f), ov, par.qdil, par.qdil * f, False
    if clave == "API_DIL":
        if not par.api_dil:
            return None
        p2 = _clon(pozo, api_dil=par.api_dil * f)
        p2.fluido = ModeloFluido(pozo.perfil, par.tcab, par.tyac, par.sgw, cfg(pozo.db, "phi_100_pal_rhodes"),
                                 cfg(pozo.db, "corte_agua_inversion"), par.api_dil * f, par.visc_dil, par.t_visc_dil)
        return p2, ov, par.api_dil, par.api_dil * f, False
    return None


def _medir(opt: OptimizadorVFD, p2, ov: Dict[str, float], pip_min: float, solo_act: bool, rpm_factor: float = 1.0) -> Dict[str, Any]:
    """Qo a RPM actual (A) y Qo máximo seguro tras re-optimizar (B) con la variante aplicada."""
    out: Dict[str, Any] = dict(qo_act=np.nan, ok_act=None, qo_max=np.nan, lim=None, rpm=np.nan)
    opt.ov = dict(ov)
    try:
        rpm = p2.par.rpm_actual
        if rpm:
            s = p2.simular(float(rpm * rpm_factor))
            out["qo_act"] = s["qo_bnpd"]
            cands = opt.evaluar_candados(p2, s, pip_min)
            out["ok_act"] = all(c.ok for c in cands if c.evaluado)
        if not solo_act:
            b = opt.buscar(p2, pip_min)
            out["qo_max"] = float(b["sim"]["qo_bnpd"]) if b["sim"] is not None else 0.0
            out["lim"] = b["limitante"]
            out["rpm"] = float(b["rpm"]) if b["rpm"] is not None else np.nan
    finally:
        opt.ov = {}
    return out


def sensibilidad(opt: OptimizadorVFD, pozo, pip_min: Optional[float] = None, d: float = 0.10,
                 progreso: Optional[Callable[[int, int, str], None]] = None,
                 cancelado: Optional[Callable[[], bool]] = None) -> ResultadoSensibilidad:
    """
    Cambia cada variable ±d y mide Qo (A: a RPM actual; B: máximo seguro re-optimizado). `pozo` = PozoNodal ya calibrado.
    No escribe nada en la base de datos ni en la bitácora (usa `buscar`, no `optimizar`).
    """
    pip_min = float(opt.db.get_config("pip_min_psi") if pip_min is None else pip_min)
    res = ResultadoSensibilidad(pozo.par.id_pozo, d)
    base = _medir(opt, pozo, {}, pip_min, False)
    res.qo_act_base, res.qo_max_base, res.rpm_opt_base, res.limitante_base = base["qo_act"], base["qo_max"], base["rpm"], base["lim"]
    filas = []
    for i, (clave, nombre, grupo, unidad) in enumerate(VARIABLES, 1):
        if cancelado and cancelado():
            res.notas.append("Cálculo cancelado: la tabla está incompleta.")
            break
        if progreso:
            progreso(i, len(VARIABLES), nombre)
        vals = {}
        for signo, lado in ((-1, "bajo"), (+1, "alto")):
            v = _variante(clave, signo * d, pozo, opt)
            if v is None:
                vals = None
                break
            p2, ov, b0, b1, solo_act = v
            rf = (b1 / b0) if clave == "RPM_HZ" else 1.0       # a igual frecuencia, la RPM cambia con la relación
            if clave == "RPM":                                    # la RPM no es parámetro del pozo: se evalúa directo
                s = p2.simular(float(b1))
                cands = opt.evaluar_candados(p2, s, pip_min)
                m = dict(qo_act=s["qo_bnpd"], ok_act=all(c.ok for c in cands if c.evaluado), qo_max=np.nan, lim=None, rpm=np.nan)
            else:
                m = _medir(opt, p2, ov, pip_min, solo_act, rf)
            vals[lado] = (b0, b1, m)
        if vals is None:
            res.notas.append(f"«{nombre}» no se evaluó: el pozo no tiene ese dato cargado.")
            continue
        b0 = vals["bajo"][0]
        mb, ma = vals["bajo"][2], vals["alto"][2]
        filas.append(dict(
            clave=clave, variable=nombre, grupo=grupo, unidad=unidad, base=b0, valor_bajo=vals["bajo"][1], valor_alto=vals["alto"][1],
            qo_act_bajo=mb["qo_act"], qo_act_alto=ma["qo_act"], ok_act_bajo=mb["ok_act"], ok_act_alto=ma["ok_act"],
            qo_max_bajo=mb["qo_max"], qo_max_alto=ma["qo_max"], lim_bajo=mb["lim"], lim_alto=ma["lim"],
            efecto_act=abs(ma["qo_act"] - mb["qo_act"]) if np.isfinite(ma["qo_act"]) and np.isfinite(mb["qo_act"]) else np.nan,
            efecto_max=abs(ma["qo_max"] - mb["qo_max"]) if np.isfinite(ma["qo_max"]) and np.isfinite(mb["qo_max"]) else np.nan))
    t = pd.DataFrame(filas)
    if not t.empty:
        ref = res.qo_max_base if res.qo_max_base else (res.qo_act_base or 1.0)
        t["efecto_max_pct"] = t["efecto_max"] / ref * 100.0
        t["efecto_act_pct"] = t["efecto_act"] / (res.qo_act_base or 1.0) * 100.0
        t["orden"] = t["efecto_max"].fillna(-1)                       # RPM (sin efecto máx.) va al final del ranking B
        t = t.sort_values(["orden", "efecto_act"], ascending=False).reset_index(drop=True).drop(columns="orden")
        t.insert(0, "rank", np.arange(1, len(t) + 1))
    res.tabla = t
    if res.limitante_base:
        res.notas.append(f"Con los datos actuales el Qo máximo está limitado por: {res.limitante_base}. Las variables que no mueven ese "
                         "candado no cambian el máximo (efecto 0 es un resultado válido, no un error).")
    return res


def ranking_global(resultados: List[ResultadoSensibilidad]) -> pd.DataFrame:
    """Promedia el efecto (% de Qo máx.) de cada variable en todos los pozos y las ordena."""
    filas = []
    for r in resultados:
        if r.tabla is None or r.tabla.empty:
            continue
        for _, f in r.tabla.iterrows():
            filas.append(dict(pozo=r.id_pozo, clave=f["clave"], variable=f["variable"], grupo=f["grupo"],
                              efecto_max_pct=f["efecto_max_pct"], efecto_act_pct=f["efecto_act_pct"]))
    if not filas:
        return pd.DataFrame()
    d = pd.DataFrame(filas)
    g = d.groupby(["clave", "variable", "grupo"], sort=False).agg(
        efecto_max_pct=("efecto_max_pct", "mean"), efecto_act_pct=("efecto_act_pct", "mean"), pozos=("pozo", "nunique")).reset_index()
    g["orden"] = g["efecto_max_pct"].fillna(-1)
    g = g.sort_values(["orden", "efecto_act_pct"], ascending=False).drop(columns="orden").reset_index(drop=True)
    g.insert(0, "rank", np.arange(1, len(g) + 1))
    return g


def dibujar_tornado(fig, res: ResultadoSensibilidad, metrica: str = "max", titulo: Optional[str] = None):
    """Tornado horizontal: barra desde el Qo base hasta Qo(−d) y Qo(+d) de cada variable. `metrica`: 'max' (re-optimizado) o 'act'."""
    fig.clear()
    ax = fig.add_subplot(111)
    t = res.tabla
    if t is None or t.empty:
        ax.text(0.5, 0.5, "Sin resultados de sensibilidad", ha="center", transform=ax.transAxes)
        return
    cb, ca = ("qo_max_bajo", "qo_max_alto") if metrica == "max" else ("qo_act_bajo", "qo_act_alto")
    base = res.qo_max_base if metrica == "max" else res.qo_act_base
    d = t.dropna(subset=[cb, ca]).copy()
    if d.empty:
        ax.text(0.5, 0.5, "Esta métrica no aplica a las variables evaluadas", ha="center", transform=ax.transAxes)
        return
    d["swing"] = (d[ca] - d[cb]).abs()
    d = d.sort_values("swing")
    ypos = np.arange(len(d))
    for yi, (_, f) in zip(ypos, d.iterrows()):
        for q, lado, color in ((f[cb], "bajo", "#ef6c00"), (f[ca], "alto", "#1565c0")):
            ax.barh(yi, q - base, left=base, color=color, alpha=.85, height=.55)
            ax.text(q, yi, f" {q - base:+.1f}", va="center", ha="left" if q >= base else "right", fontsize=7)
    ax.axvline(base, color="black", lw=1)
    ax.set_yticks(ypos)
    import textwrap
    ax.set_yticklabels([textwrap.fill(str(v), 30) for v in d["variable"]], fontsize=7)
    ax.set_xlabel("Qo (BNPD)" + (" · máximo seguro tras re-optimizar" if metrica == "max" else " · a la RPM actual"))
    ax.set_title(titulo or f"{res.id_pozo}: qué variables mueven más el Qo (±{res.d * 100:.0f} %)", fontsize=10)
    ax.grid(axis="x", alpha=.3)
    from matplotlib.patches import Patch
    try:
        fig.tight_layout()
    except Exception:
        pass
    ax.legend(handles=[Patch(color="#ef6c00", label=f"−{res.d * 100:.0f} %"), Patch(color="#1565c0", label=f"+{res.d * 100:.0f} %")], fontsize=7,
              loc="lower right")
