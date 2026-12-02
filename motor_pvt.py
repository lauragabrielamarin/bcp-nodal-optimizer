# -*- coding: utf-8 -*-
"""
motor_pvt.py
============
Módulo 2 - Propiedades PVT del crudo extrapesado de extra-heavy oil fields, cotejo contra laboratorio y mezcla
con diluente (extra-heavy oil field).

ÁRBOL DE RESPALDO (de mayor a menor precisión) - lo decide `ResolverPVT.resolver(id_pozo)`:

  Nivel 1  PVT propio del pozo      -> hay muestra de laboratorio con pozo_origen == pozo.
  Nivel 2  PVT heredado por ARENA   -> otro pozo de la misma arena (Oligoceno / Arenas Basales)
                                       tiene laboratorio; se hereda y se ajusta por T del pozo.
  Nivel 3  PVT SINTÉTICO XHO        -> ninguna muestra para la arena: correlaciones de crudo
                                       extrapesado (selección por EAP global si existe algún
                                       laboratorio de otra arena; si no, prior fijo).

Bitácora: "Pozo sin muestra PVT propia — Propiedades generadas mediante: Heredado de Arena [X]"
o "... Synthetic extra-heavy PVT".

UNIDADES: P en psia (lpca), T en °F, Rs en scf/STB (PCN/BN), Bo en bbl/STB (BY/BN), ρ en g/cm³,
μ en cP, γg (aire = 1), °API a 60 °F.

CORRELACIONES (published literature):
  Pb / Rs : De Ghetto-Paone-Villa (SPE 28904/30316), López-Castillo-Rojas 2014, TOTAL C.F.P.
  Bo      : Vázquez-Beggs (la usa De Ghetto sin modificar), TOTAL C.F.P., López-Castillo-Rojas 2014
  ρo      : López-Castillo-Rojas 2014  y  balance de masa con el Bo
  Co      : De Ghetto (extrapesado / pesado)
  μ muerto: Kartoatmodjo-Schmidt, Egbogah-Ng, Beggs-Robinson   (+ interpolación de laboratorio)
  μ vivo  : López-Castillo-Rojas (exp A), cadena [μ muerto → Beggs-Robinson → Vázquez-Beggs P>Pb]
  Mezcla  : Lederer con α de Shu (1984).

NOTAS DE VERIFICACIÓN (checked against laboratory reports):
  * El Bo de López-Castillo-Rojas, tal como está impreso en la lámina 20, da ≈0.945 (<1: imposible
    para crudo vivo) => la ecuación está incompleta/mal transcrita. Se mantiene en el cotejo para
    que el EAP la descarte, pero NO se usa como prior del modo sintético.
  * La viscosidad de crudo muerto de De Ghetto NO aparece en las láminas (solo Pb, Rs y Co) y no se
    pudo verificar en la literatura abierta: no se inventó; se usan Kartoatmodjo/Egbogah/Beggs-Robinson.
  * De Ghetto (°API > 10): la constante de T en Pb ('10^0.0020·T') se leyó de una lámina con símbolos
    superpuestos: verificar contra SPE 30316 si se usa fuera de °API ≤ 10.

Dependencias: numpy, pandas.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from auditoria_log import Bitacora, obtener_bitacora
from base_datos import BaseDatos

MOD = "motor_pvt"
RANKINE = 459.67


class DatosInsuficientes(Exception):
    """Faltan datos obligatorios; el mensaje indica cuáles (la GUI lo muestra al usuario)."""


# =====================================================================================
# 1. CORRELACIONES PURAS (todas aceptan escalares o arreglos numpy)
# =====================================================================================
def sg_petroleo(api: float) -> float:
    """Gravedad específica del petróleo (agua = 1) a partir de °API."""
    return 141.5 / (131.5 + api)


def api_desde_sg(sg: float) -> float:
    return 141.5 / sg - 131.5


def sgg_corregida(sgg_sep: float, api: float, t_sep_f: Optional[float] = None,
                  p_sep_psia: Optional[float] = None) -> float:
    """γg corregida a separador de 114.7 psia (De Ghetto). Sin datos de separador devuelve γg tal cual."""
    if t_sep_f is None or p_sep_psia is None:
        return sgg_sep
    return sgg_sep * (1.0 + 0.5912e-4 * api * t_sep_f * np.log10(p_sep_psia / 114.7))


# ------------------------------ Presión de burbuja  Pb = f(Rs) ---------------------------------
def pb_de_ghetto(rs, sgg, t, api):
    """
    De Ghetto-Paone-Villa. °API ≤ 10 (extrapesado): inversa de la modificación de Standing
        Rs = γg·[(Pb/10.7025)·10^(0.0169·API − 0.00156·T)]^1.1128
    °API > 10 (pesado): Pb = 15.7286·(Rs/γg)^0.7885 · 10^(0.0020·T) / 10^(0.0142·API)   [ver nota de módulo].
    """
    rs = np.maximum(np.asarray(rs, float), 1e-9)
    if api <= 10:
        return 10.7025 * (rs / sgg) ** (1 / 1.1128) * 10 ** (0.00156 * t - 0.0169 * api)
    return 15.7286 * (rs / sgg) ** 0.7885 * 10 ** (0.0020 * t) / 10 ** (0.0142 * api)


def pb_lcr(rs, sgg, t, api):
    """López-Castillo-Rojas (2014), XHO (Arecuna/Bare): Pb = 92.8034 + 6.77638·(Rs/γg) + 0.688117·T − 24.0569·API."""
    return 92.8034 + 6.77638 * (np.asarray(rs, float) / sgg) + 0.688117 * t - 24.0569 * api


def pb_total(rs, sgg, t, api):
    """
    TOTAL C.F.P.: Pb = C1·(Rs/γg)^C2 · 10^(C3·T − C4·API), T en °F, coeficientes por rango de °API:
        API ≤ 10        : C1 = 12.847    C2 = 0.9636  C3 =  0.000993  C4 = 0.034170
        10 < API ≤ 35   : C1 = 25.2755   C2 = 0.7617  C3 =  0.000835  C4 = 0.011292
        35 < API        : C1 = 216.4711  C2 = 0.6922  C3 = −0.000427  C4 = 0.023140
    Verificado contra el código de la librería petpropy (verificar_calculos.py --comparar): los tres juegos coinciden.
    """
    rs = np.maximum(np.asarray(rs, float), 1e-9)
    if api <= 10:
        c1, c2, c3, c4 = 12.847, 0.9636, 0.000993, 0.034170
    elif api <= 35:
        c1, c2, c3, c4 = 25.2755, 0.7617, 0.000835, 0.011292
    else:
        c1, c2, c3, c4 = 216.4711, 0.6922, -0.000427, 0.023140
    return c1 * (rs / sgg) ** c2 * 10 ** (c3 * t - c4 * api)


# ------------------------------ Solubilidad  Rs = f(P) -----------------------------------------
def rs_de_ghetto(p, sgg, t, api):
    """De Ghetto. Extrapesado: Rs = γg·[(P/10.7025)·10^(0.0169·API−0.00156·T)]^1.1128 ;
    pesado: Rs = γg·P^1.2057/56.434 · 10^(10.9267·API/(T+460))."""
    p = np.maximum(np.asarray(p, float), 1e-6)
    if api <= 10:
        return sgg * ((p / 10.7025) * 10 ** (0.0169 * api - 0.00156 * t)) ** 1.1128
    return sgg * p ** 1.2057 / 56.434 * 10 ** (10.9267 * api / (t + 460.0))


def rs_lcr(p, sgg, t, api):
    """López-Castillo-Rojas (2014): Rs = −35.6135 + 0.0830159·Pb − 0.052482·T + 51.479·γg + 1.98597·API (≥0)."""
    return np.maximum(-35.6135 + 0.0830159 * np.asarray(p, float) - 0.052482 * t + 51.479 * sgg + 1.98597 * api, 0.0)


def rs_total(p, sgg, t, api):
    """TOTAL C.F.P.: Rs = γg·[Pb·10^(F·API − G·T)/E]^H, E=12.2651 F=0.030405 G=0 H=0.9699 (solo el juego de °API ≤ 10;
    para °API > 10 existen otros coeficientes que NO están implementados ni verificados: no usar fuera de los crudos extrapesados)."""
    p = np.maximum(np.asarray(p, float), 1e-6)
    return sgg * ((p * 10 ** (0.030405 * api - 0.0 * t)) / 12.2651) ** 0.9699


# ------------------------------ Factor volumétrico Bo (a Pb, función de Rs) ---------------------
def bo_vazquez_beggs(rs, sgg, t, api):
    """Vázquez-Beggs (°API ≤ 30): Bo = 1 + 4.677e-4·Rs + (T−60)(API/γg)(1.751e-5 − 1.811e-8·Rs)."""
    rs = np.asarray(rs, float)
    return 1.0 + 4.677e-4 * rs + (t - 60.0) * (api / sgg) * (1.751e-5 - 1.811e-8 * rs)


def bo_total(rs, sgg, t, api):
    """TOTAL C.F.P. (forma de Vázquez-Beggs): 1.022 + 4.875e-4·Rs − 2.009e-6·(T−60)·API/γg + 17.569e-9·Rs·(T−60)·API/γg."""
    rs = np.asarray(rs, float)
    x = (t - 60.0) * api / sgg
    return 1.022 + 4.875e-4 * rs - 2.009e-6 * x + 17.569e-9 * rs * x


def bo_lcr(rs, sgg, t, api):
    """López-Castillo-Rojas, lámina 20 (¡transcripción incompleta: da Bo<1, ver nota de módulo!)."""
    return 0.93176 - 0.000422061 * t + 0.000372363 * np.asarray(rs, float) + 0.0545485 * sgg + 0.00159098 * api


# ------------------------------ Densidad y compresibilidad --------------------------------------
def rho_lcr(p, rs, t, sgg, api):
    """López-Castillo-Rojas (2014), densidad del petróleo (g/cm³): 1.09698 − 0.000661759·Rs − 0.000383885·T
    + 0.0000402069·P − 0.0167302·γg − 0.006956·API."""
    return (1.09698 - 0.000661759 * np.asarray(rs, float) - 0.000383885 * t
            + 0.0000402069 * np.asarray(p, float) - 0.0167302 * sgg - 0.006956 * api)


def rho_balance_masa(bo, rs, sgg, api):
    """Balance de masa (g/cm³): ρo = (γo + 0.000218·γg·Rs)/Bo   [equivale a (62.4γo+0.0136γg·Rs)/(62.4·Bo)]."""
    return (sg_petroleo(api) + 0.0002179 * sgg * np.asarray(rs, float)) / np.asarray(bo, float)


def co_de_ghetto(p, rs, t, sgg, api):
    """Compresibilidad del petróleo subsaturado (1/psi), De Ghetto:
    extrapesado Co = (−889.6 + 3.1374·Rs + 20·T − 627.3·γg − 81.4476·API)/(10^5·P);
    pesado     Co = (−2841.8 + 2.9646·Rs + 25.3439·T − 1230.5·γg + 41.91·API)/(10^5·P)."""
    p = np.maximum(np.asarray(p, float), 1.0)
    rs = np.asarray(rs, float)
    if api <= 10:
        num = -889.6 + 3.1374 * rs + 20.0 * t - 627.3 * sgg - 81.4476 * api
    else:
        num = -2841.8 + 2.9646 * rs + 25.3439 * t - 1230.5 * sgg + 41.91 * api
    return np.maximum(num, 1.0) / (1e5 * p)


# ------------------------------ Viscosidad -----------------------------------------------------
def mu_muerto_kartoatmodjo(t, api):
    """Kartoatmodjo-Schmidt (1994), crudo muerto: μod = 16·10^8·T^−2.8177·[log10 API]^(5.7526·log10 T − 26.9718)."""
    t = np.asarray(t, float)
    return 16.0e8 * t ** -2.8177 * np.log10(api) ** (5.7526 * np.log10(t) - 26.9718)


def mu_muerto_egbogah(t, api):
    """Egbogah-Ng (1990): log10(log10(μod+1)) = 1.8653 − 0.025086·API − 0.5644·log10(T)."""
    t = np.asarray(t, float)
    return 10 ** (10 ** (1.8653 - 0.025086 * api - 0.5644 * np.log10(t))) - 1.0


def mu_muerto_beggs_robinson(t, api):
    """Beggs-Robinson (1975): μod = 10^x − 1 ; x = 10^(3.0324 − 0.02023·API)·T^−1.163."""
    t = np.asarray(t, float)
    return 10 ** (10 ** (3.0324 - 0.02023 * api) * t ** -1.163) - 1.0


def mu_saturado_beggs_robinson(mu_d, rs):
    """Beggs-Robinson (1975), crudo saturado: μob = A·μod^B ; A = 10.715(Rs+100)^−0.515 ; B = 5.44(Rs+150)^−0.338."""
    rs = np.asarray(rs, float)
    return 10.715 * (rs + 100.0) ** -0.515 * np.asarray(mu_d, float) ** (5.44 * (rs + 150.0) ** -0.338)


def mu_subsaturado_vb(mu_ob, p, pb):
    """Vázquez-Beggs (P > Pb): μ = μob·(P/Pb)^m ; m = 2.6·P^1.187·exp(−11.513 − 8.98e-5·P)."""
    p = np.asarray(p, float)
    m = 2.6 * p ** 1.187 * np.exp(-11.513 - 8.98e-5 * p)
    return np.asarray(mu_ob, float) * (np.maximum(p, pb) / pb) ** m


def mu_lcr(t, p, rs, api):
    """López-Castillo-Rojas (lámina 24): μ = exp(A). T ≤ 148 °F: A = 15.2127 − 0.0339308·T − 0.000113009·P
    − 0.00194864·Rs − 0.374708·API ; T > 148 °F: A = 4.20953 + 0.0123087·T + 0.00011787·P − 0.00930884·Rs
    − 0.190943·API."""
    p, rs = np.asarray(p, float), np.asarray(rs, float)
    t_arr = np.asarray(t, float)
    a1 = 15.2127 - 0.0339308 * t_arr - 0.000113009 * p - 0.00194864 * rs - 0.374708 * api
    a2 = 4.20953 + 0.0123087 * t_arr + 0.00011787 * p - 0.00930884 * rs - 0.190943 * api
    return np.exp(np.where(t_arr <= 148.0, a1, a2))


CORR_PB = {"DE_GHETTO": pb_de_ghetto, "LOPEZ_CASTILLO_ROJAS": pb_lcr, "TOTAL_CFP": pb_total}
CORR_RS = {"DE_GHETTO": rs_de_ghetto, "LOPEZ_CASTILLO_ROJAS": rs_lcr, "TOTAL_CFP": rs_total}
CORR_BO = {"VAZQUEZ_BEGGS": bo_vazquez_beggs, "TOTAL_CFP": bo_total, "LOPEZ_CASTILLO_ROJAS": bo_lcr}
CORR_MU_MUERTO = {"KARTOATMODJO": mu_muerto_kartoatmodjo, "EGBOGAH": mu_muerto_egbogah,
                  "BEGGS_ROBINSON": mu_muerto_beggs_robinson}
NOMBRES = {
    "DE_GHETTO": "De Ghetto et al. (1994/95)", "LOPEZ_CASTILLO_ROJAS": "López-Castillo-Rojas (2014)",
    "TOTAL_CFP": "TOTAL C.F.P.", "VAZQUEZ_BEGGS": "Vázquez-Beggs", "KARTOATMODJO": "Kartoatmodjo-Schmidt",
    "EGBOGAH": "Egbogah-Ng", "BEGGS_ROBINSON": "Beggs-Robinson", "LAB_INTERPOLACION": "Interpolación de tabla de laboratorio",
    "LCR_DIRECTA": "López-Castillo-Rojas (exp A)",
}
# Prior del modo sintético cuando NO existe ningún laboratorio (ver nota sobre Bo en el docstring)
PRIOR_SINTETICO = {"pb": "DE_GHETTO", "rs": "DE_GHETTO", "bo": "VAZQUEZ_BEGGS", "rho": "BALANCE_VAZQUEZ_BEGGS",
                   "mu_muerto": "KARTOATMODJO", "mu_vivo": "CADENA_KARTOATMODJO"}
RANGOS_LCR = {"rs": (12, 110), "sgg": (0.5086, 0.74), "t": (124, 330), "api": (7.4, 14.5)}


def _como_salida(x, referencia):
    """Devuelve float si la entrada era escalar, ndarray si era arreglo."""
    return float(x) if np.ndim(referencia) == 0 and np.ndim(x) == 0 else np.asarray(x, float)


# =====================================================================================
# 2. MEZCLA CON DILUYENTE (Lederer / Shu)
# =====================================================================================
def estimar_visc_diluente(api_dil: float, t_f: float) -> float:
    """Viscosidad del diluente (cP) con Beggs-Robinson de crudo muerto (válido para fluidos livianos)."""
    return float(max(mu_muerto_beggs_robinson(t_f, api_dil), 0.2))


def estimar_api_diluente(api_mezcla: float, api_crudo: float, qo_bnpd: float, qdil_bpd: float) -> Optional[float]:
    """
    Estimación gruesa del °API del diluente por balance volumétrico de gravedades específicas:
        SG_mezcla·(Qo+Qd) = SG_crudo·Qo + SG_dil·Qd   (mezcla ideal, sin evaporación).
    Úsese solo como orientación (el dato real debe venir de la ficha del diluente).
    """
    if not (qdil_bpd and qdil_bpd > 0 and qo_bnpd and qo_bnpd > 0 and api_mezcla and api_crudo):
        return None
    sg_d = (sg_petroleo(api_mezcla) * (qo_bnpd + qdil_bpd) - sg_petroleo(api_crudo) * qo_bnpd) / qdil_bpd
    if sg_d <= 0.5 or sg_d >= sg_petroleo(api_crudo):
        return None
    return float(api_desde_sg(sg_d))


def mezcla_lederer(mu_o, mu_d, x_dil: float, rho_o_gcc: float, rho_d_gcc: float,
                   alpha: Optional[float] = None) -> Tuple[Any, float]:
    """
    Viscosidad de la mezcla crudo + diluente (Lederer, 1933), x en FRACCIÓN VOLUMÉTRICA:
        ln μm = [xo/(xo + α·xd)]·ln μo + [α·xd/(xo + α·xd)]·ln μd
    α (Shu, 1984): α = 17.04·(ρo−ρd)^0.5237·ρo^3.2745·ρd^1.6316 / ln(μo/μd)   (ρ en g/cm³).
    Devuelve (μ_mezcla, α).
    """
    mu_o = np.asarray(mu_o, float)
    x_d = float(np.clip(x_dil, 0.0, 0.95))
    x_o = 1.0 - x_d
    if x_d <= 0:
        return mu_o, 0.0
    if alpha is None:
        dr = max(rho_o_gcc - rho_d_gcc, 1e-3)
        ln_ratio = np.maximum(np.log(np.maximum(mu_o / mu_d, 1.0001)), 1e-3)
        alpha = 17.04 * dr ** 0.5237 * rho_o_gcc ** 3.2745 * rho_d_gcc ** 1.6316 / ln_ratio
    alpha = np.asarray(alpha, float)
    w_o = x_o / (x_o + alpha * x_d)
    ln_m = w_o * np.log(mu_o) + (1.0 - w_o) * np.log(mu_d)
    return np.exp(ln_m), float(np.mean(alpha))


# =====================================================================================
# 3. LABORATORIO: muestra, ajuste Walther e interpolación de viscosidades
# =====================================================================================
class AjusteWalther:
    """Ajuste de Walther / ASTM D341:  log10(log10(μ+0.7)) = a + b·log10(T_R). Dos o más puntos (T °F, μ cP)."""

    def __init__(self, temps_f, mus_cp):
        x = np.log10(np.asarray(temps_f, float) + RANKINE)
        y = np.log10(np.log10(np.asarray(mus_cp, float) + 0.7))
        self.b, self.a = np.polyfit(x, y, 1) if len(x) >= 2 else (0.0, float(y[0]))

    def __call__(self, t_f):
        x = np.log10(np.asarray(t_f, float) + RANKINE)
        return 10 ** (10 ** (self.a + self.b * x)) - 0.7


def _interp_temp(temps, mus, t):
    """
    μ a temperatura t a partir de pares (T, μ) ordenados. Dentro del rango: interpolación lineal de
    ln μ vs 1/T_R (exacta en los nodos). Fuera del rango: Walther con los 3 puntos más cercanos.
    """
    temps, mus = np.asarray(temps, float), np.asarray(mus, float)
    o = np.argsort(temps)
    temps, mus = temps[o], mus[o]
    if len(temps) == 1:
        return float(mus[0])
    if temps[0] <= t <= temps[-1]:
        x = 1.0 / (temps + RANKINE)
        oo = np.argsort(x)
        return float(np.exp(np.interp(1.0 / (t + RANKINE), x[oo], np.log(mus)[oo])))
    idx = slice(0, min(3, len(temps))) if t < temps[0] else slice(max(len(temps) - 3, 0), len(temps))
    return float(AjusteWalther(temps[idx], mus[idx])(t))


def _interp_p(ps, mus, p):
    """ln μ lineal en P; fuera del rango se extrapola con la pendiente del tramo extremo."""
    ps, mus = np.asarray(ps, float), np.asarray(mus, float)
    o = np.argsort(ps)
    ps, mus = ps[o], np.log(mus[o])
    if len(ps) == 1:
        return float(np.exp(mus[0]))
    if p < ps[0]:
        s = (mus[1] - mus[0]) / (ps[1] - ps[0])
        return float(np.exp(mus[0] + s * (p - ps[0])))
    if p > ps[-1]:
        s = (mus[-1] - mus[-2]) / (ps[-1] - ps[-2])
        return float(np.exp(mus[-1] + s * (p - ps[-1])))
    return float(np.exp(np.interp(p, ps, mus)))


@dataclass
class MuestraLab:
    """Muestra PVT de laboratorio (cabecera + puntos) tal como está en SQLite."""
    id_muestra: str
    pozo_origen: str
    arena: str
    api60: float
    rs_flash: float
    pb: float
    tyac: float
    bo_pb: float
    rho_pb: Optional[float] = None
    sgg: Optional[float] = None
    informe: str = ""
    puntos: pd.DataFrame = field(default_factory=pd.DataFrame)

    @classmethod
    def desde_db(cls, db: BaseDatos, id_muestra: str) -> "MuestraLab":
        cab, pts = db.leer_pvt_lab(id_muestra)
        if cab is None:
            raise KeyError(id_muestra)
        return cls(id_muestra=cab["id_muestra"], pozo_origen=str(cab.get("pozo_origen") or ""),
                   arena=str(cab.get("arena") or ""), api60=float(cab["api60"]), rs_flash=float(cab["rs_flash_pcn_bn"]),
                   pb=float(cab["pb_psia"]), tyac=float(cab["tyac_f"]), bo_pb=float(cab["bo_pb"]),
                   rho_pb=cab.get("rho_pb_gcc"), sgg=cab.get("sgg"), informe=str(cab.get("informe") or ""), puntos=pts)

    def _p(self, tipo: str) -> pd.DataFrame:
        return self.puntos[self.puntos["tipo"] == tipo] if len(self.puntos) else pd.DataFrame()


class LabViscosidad:
    """Interpolación de las viscosidades medidas (crudo muerto y vivo) a cualquier (P, T)."""

    def __init__(self, muestra: MuestraLab):
        d = muestra._p("MUERTO").dropna(subset=["temp_f", "visc_cp"])
        v = muestra._p("VIVO").dropna(subset=["temp_f", "presion_psi", "visc_cp"])
        self.td, self.md = d["temp_f"].to_numpy(float), d["visc_cp"].to_numpy(float)
        self.vivo: Dict[float, Tuple[np.ndarray, np.ndarray]] = {
            float(t): (g["presion_psi"].to_numpy(float), g["visc_cp"].to_numpy(float)) for t, g in v.groupby("temp_f")}
        self.tv = np.array(sorted(self.vivo))
        self.tiene_muerto, self.tiene_vivo = len(self.td) >= 2, len(self.tv) >= 2

    def mu_muerto(self, t: float) -> float:
        return _interp_temp(self.td, self.md, t)

    def _mu_vivo_a_T(self, p: float, t: float, temps=None, vivo=None) -> float:
        temps = self.tv if temps is None else temps
        vivo = self.vivo if vivo is None else vivo
        mus = [_interp_p(*vivo[T], p) for T in temps]
        return _interp_temp(temps, mus, t)

    def mu_vivo(self, p: float, t: float) -> float:
        """
        μ del crudo con gas en solución a (P, T). Si T está por debajo de la menor T medida con gas
        (p. ej. 130 °F; el equipo no mide a Tyac) se usa μ_muerto(T)·[μ_vivo/μ_muerto]_{T mín},
        suposición: la razón vivo/muerto es poco sensible a T.
        """
        if not self.tiene_vivo:
            return self.mu_muerto(t)
        tmin = self.tv.min()
        if t >= tmin or not self.tiene_muerto:
            return self._mu_vivo_a_T(p, t)
        razon = self._mu_vivo_a_T(p, tmin) / self.mu_muerto(tmin)
        return self.mu_muerto(t) * razon

    # -- validación cruzada: ¿cuánto se equivoca la interpolación en una temperatura NO usada? --
    def eap_cv_muerto(self, t_max: Optional[float] = None) -> Tuple[float, float, int]:
        """EAP (%), sesgo (%) y n por validación cruzada; con `t_max` solo se evalúan las T ≤ t_max."""
        e = []
        for i in range(len(self.td)):
            if t_max is not None and self.td[i] > t_max:
                continue
            m = np.arange(len(self.td)) != i
            pred = _interp_temp(self.td[m], self.md[m], self.td[i])
            e.append((pred - self.md[i]) / self.md[i])
        e = np.array(e)
        return (float(np.mean(np.abs(e)) * 100), float(np.mean(e) * 100), len(e)) if len(e) else (np.nan, np.nan, 0)

    def eap_cv_vivo(self, t_max: Optional[float] = None) -> Tuple[float, float, int]:
        e = []
        for Ti in self.tv:
            if t_max is not None and Ti > t_max:
                continue
            otros = np.array([T for T in self.tv if T != Ti])
            if len(otros) < 2:
                continue
            for p, mu in zip(*self.vivo[Ti]):
                pred = self._mu_vivo_a_T(p, Ti, temps=otros)
                e.append((pred - mu) / mu)
        e = np.array(e)
        return (float(np.mean(np.abs(e)) * 100), float(np.mean(e) * 100), len(e)) if len(e) else (np.nan, np.nan, 0)


# =====================================================================================
# 4. COTEJO CONTRA LABORATORIO (EAP) Y SELECCIÓN AUTOMÁTICA + BITÁCORA
# =====================================================================================
def _nombre_corr(corr: str) -> str:
    """'CADENA_EGBOGAH' -> 'Cadena Egbogah-Ng' ; 'BALANCE_TOTAL_CFP' -> 'Balance de masa + Bo TOTAL C.F.P.'."""
    if corr in NOMBRES:
        return NOMBRES[corr]
    for pref, txt in (("CADENA_", "Cadena "), ("BALANCE_", "Balance de masa + Bo ")):
        if corr.startswith(pref):
            return txt + NOMBRES.get(corr[len(pref):], corr[len(pref):])
    return corr


def eap(pred, obs) -> Tuple[float, float]:
    """Error Absoluto Promedio (%) y sesgo medio (%)  [(pred−obs)/obs]."""
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    rel = (pred - obs) / obs
    return float(np.mean(np.abs(rel)) * 100), float(np.mean(rel) * 100)


@dataclass
class ResultadoCotejo:
    id_muestra: str
    sgg_usado: float
    tabla: pd.DataFrame
    seleccion: Dict[str, str]
    checks: List[Dict[str, Any]]
    representativa: bool
    texto: str


def _cadena_viscosidad(dead_fn, api, rs, pb, t, p):
    mu_d = dead_fn(t, api)
    mu_ob = mu_saturado_beggs_robinson(mu_d, rs)
    return mu_subsaturado_vb(mu_ob, p, pb)


def cotejar_muestra(m: MuestraLab, sgg: float, eap_pobre: float = 25.0,
                    t_max_visc: float = 160.0) -> ResultadoCotejo:
    """
    Compara TODAS las correlaciones contra los datos experimentales de la muestra, calcula EAP y sesgo,
    elige la de menor EAP por propiedad y redacta la bitácora técnica que justifica la elección.
    Propiedades: pb, rs, bo, rho (ρ de ECC, P ≥ Pb), co, mu_muerto, mu_vivo.

    VISCOSIDAD: el campo opera a 85-135 °F, pero el laboratorio mide hasta 250 °F. Además del EAP sobre
    todo el rango (`eap_pct`) se calcula el EAP en la VENTANA OPERATIVA T ≤ `t_max_visc` (`eap_op_pct`), y
    la selección usa este último cuando existe (una correlación buena a 130 °F no debe descartarse por
    fallar a 250 °F, donde el pozo nunca opera).
    """
    filas: List[Dict[str, Any]] = []

    def add(prop, corr, pred, obs, nota="", T=None):
        e, s = eap(pred, obs)
        e_op = np.nan
        if T is not None:
            msk = np.asarray(T, float) <= t_max_visc
            if msk.any():
                e_op = eap(np.asarray(pred, float)[msk], np.asarray(obs, float)[msk])[0]
        filas.append(dict(propiedad=prop, correlacion=corr, nombre=_nombre_corr(corr),
                          n=int(np.size(obs)), eap_pct=e, eap_op_pct=e_op, sesgo_pct=s, nota=nota))

    def nota_rango(corr):
        if corr != "LOPEZ_CASTILLO_ROJAS":
            return ""
        fuera = [n for n, v, (lo, hi) in (("Rs", m.rs_flash, RANGOS_LCR["rs"]), ("T", m.tyac, RANGOS_LCR["t"]),
                                           ("°API", m.api60, RANGOS_LCR["api"]), ("γg", sgg, RANGOS_LCR["sgg"]))
                 if not lo <= v <= hi]
        return ("fuera de rango de validez: " + ", ".join(fuera)) if fuera else ""

    for k, f in CORR_PB.items():
        add("pb", k, f(m.rs_flash, sgg, m.tyac, m.api60), m.pb, nota_rango(k))
    for k, f in CORR_RS.items():
        add("rs", k, f(m.pb, sgg, m.tyac, m.api60), m.rs_flash, nota_rango(k))
    for k, f in CORR_BO.items():
        bo = float(f(m.rs_flash, sgg, m.tyac, m.api60))
        add("bo", k, bo, m.bo_pb, "valor < 1: ecuación incompleta" if bo < 1.0 else nota_rango(k))

    ecc = m._p("ECC")
    ecc_rho = ecc.dropna(subset=["densidad_gcc"]) if len(ecc) else pd.DataFrame()
    if len(ecc_rho):
        P, R = ecc_rho["presion_psi"].to_numpy(float), ecc_rho["densidad_gcc"].to_numpy(float)
        add("rho", "LCR_DIRECTA", rho_lcr(P, m.rs_flash, m.tyac, sgg, m.api60), R, nota_rango("LOPEZ_CASTILLO_ROJAS"))
        for kb, fb in CORR_BO.items():
            rho_b = rho_balance_masa(float(fb(m.rs_flash, sgg, m.tyac, m.api60)), m.rs_flash, sgg, m.api60)
            co = co_de_ghetto(0.5 * (P + m.pb), m.rs_flash, m.tyac, sgg, m.api60)
            add("rho", f"BALANCE_{kb}", rho_b * np.exp(co * (P - m.pb)), R,
                f"balance de masa con Bo {NOMBRES[kb]}")
    ecc_co = ecc.dropna(subset=["co_1_psi"]) if len(ecc) else pd.DataFrame()
    if len(ecc_co):
        P = ecc_co["presion_psi"].to_numpy(float)
        add("co", "DE_GHETTO", co_de_ghetto(P, m.rs_flash, m.tyac, sgg, m.api60), ecc_co["co_1_psi"].to_numpy(float))

    lab = LabViscosidad(m)
    d = m._p("MUERTO").dropna(subset=["temp_f", "visc_cp"])
    if len(d):
        T, MU = d["temp_f"].to_numpy(float), d["visc_cp"].to_numpy(float)
        for k, f in CORR_MU_MUERTO.items():
            add("mu_muerto", k, f(T, m.api60), MU, "correlación para crudos más livianos" if k != "KARTOATMODJO" else "", T=T)
        if lab.tiene_muerto:
            e, s, n = lab.eap_cv_muerto()
            filas.append(dict(propiedad="mu_muerto", correlacion="LAB_INTERPOLACION", nombre=NOMBRES["LAB_INTERPOLACION"],
                              n=n, eap_pct=e, eap_op_pct=lab.eap_cv_muerto(t_max_visc)[0], sesgo_pct=s,
                              nota="validación cruzada (se omite cada temperatura)"))
    v = m._p("VIVO").dropna(subset=["temp_f", "presion_psi", "visc_cp"])
    if len(v):
        T, P, MU = (v[c].to_numpy(float) for c in ("temp_f", "presion_psi", "visc_cp"))
        add("mu_vivo", "LCR_DIRECTA", mu_lcr(T, P, m.rs_flash, m.api60), MU, nota_rango("LOPEZ_CASTILLO_ROJAS"), T=T)
        for k, f in CORR_MU_MUERTO.items():
            add("mu_vivo", f"CADENA_{k}", _cadena_viscosidad(f, m.api60, m.rs_flash, m.pb, T, P), MU,
                f"μ muerto {NOMBRES[k]} → Beggs-Robinson → Vázquez-Beggs", T=T)
        if lab.tiene_vivo:
            e, s, n = lab.eap_cv_vivo()
            filas.append(dict(propiedad="mu_vivo", correlacion="LAB_INTERPOLACION", nombre=NOMBRES["LAB_INTERPOLACION"],
                              n=n, eap_pct=e, eap_op_pct=lab.eap_cv_vivo(t_max_visc)[0], sesgo_pct=s,
                              nota="validación cruzada (se omite cada temperatura)"))

    tabla = pd.DataFrame(filas)
    # EAP que decide: ventana operativa si existe; si no, el global
    tabla["eap_sel_pct"] = tabla["eap_op_pct"].where(tabla["eap_op_pct"].notna(), tabla["eap_pct"])
    tabla["seleccionada"] = False
    seleccion: Dict[str, str] = {}
    for prop, g in tabla.groupby("propiedad", sort=False):
        i = g["eap_sel_pct"].idxmin()
        tabla.loc[i, "seleccionada"] = True
        seleccion[prop] = tabla.loc[i, "correlacion"]

    checks = _chequeos_consistencia(m, sgg, lab)
    representativa = all(c["ok"] for c in checks)
    texto = _redactar_bitacora(m, sgg, tabla, seleccion, checks, representativa, eap_pobre, t_max_visc)
    return ResultadoCotejo(m.id_muestra, sgg, tabla, seleccion, checks, representativa, texto)


def _chequeos_consistencia(m: MuestraLab, sgg: float, lab: LabViscosidad) -> List[Dict[str, Any]]:
    """Pruebas de consistencia/representatividad del propio informe de laboratorio."""
    out: List[Dict[str, Any]] = []
    if m.rho_pb:                                         # (1) balance de masa de la muestra
        rho = float(rho_balance_masa(m.bo_pb, m.rs_flash, sgg, m.api60))
        d = (rho - m.rho_pb) / m.rho_pb * 100
        out.append(dict(prueba="Balance de masa ρ(Pb) = (γo+0.000218·γg·Rs)/Bo", ok=abs(d) <= 3.0,
                        detalle=f"ρ calculada {rho:.4f} vs laboratorio {m.rho_pb:.4f} g/cm³ ({d:+.2f} %)"))
    if lab.tiene_muerto:                                 # (2) μ muerto decrece con T
        o = np.argsort(lab.td)
        out.append(dict(prueba="μ de crudo muerto decrece con la temperatura", ok=bool(np.all(np.diff(lab.md[o]) < 0)),
                        detalle=f"{len(lab.td)} temperaturas, {lab.td.min():g}-{lab.td.max():g} °F"))
    if lab.tiene_vivo:                                   # (3) μ vivo: ↓ con T, y no decrece al subir P (P > Pb)
        ok_t, ok_p = True, True
        for p_ref in (1500.0,):
            mus = [_interp_p(*lab.vivo[T], p_ref) for T in lab.tv]
            ok_t &= bool(np.all(np.diff(mus) < 0))
        for T in lab.tv:
            ps, mu = lab.vivo[T]
            ok_p &= bool(np.all(np.diff(mu[np.argsort(ps)]) >= 0))
        out.append(dict(prueba="μ de crudo vivo: decrece con T y crece con P (P > Pb)", ok=ok_t and ok_p,
                        detalle=f"{len(lab.tv)} isotermas {lab.tv.min():g}-{lab.tv.max():g} °F"))
    if lab.tiene_vivo and lab.tiene_muerto:              # (4) μ vivo a P≈Pb no puede superar al muerto a igual T
        t0 = float(lab.tv.min())
        ps, mu = lab.vivo[t0]
        mu_pb = float(mu[np.argmin(ps)])
        mu_d = lab.mu_muerto(t0)
        out.append(dict(prueba="μ vivo (P más baja medida) ≤ μ muerto a igual T", ok=mu_pb <= mu_d * 1.05,
                        detalle=f"{t0:g} °F: vivo {mu_pb:.0f} cP vs muerto {mu_d:.0f} cP"))
    ok_pb = m.pb > 0 and m.rs_flash > 0 and m.bo_pb > 1.0
    out.append(dict(prueba="Parámetros básicos físicamente coherentes (Pb>0, Rs>0, Bo>1)", ok=ok_pb,
                    detalle=f"Pb {m.pb:g} psia, Rs {m.rs_flash:g} scf/STB, Bo {m.bo_pb:g}"))
    return out


_ETIQ_PROP = {"pb": "presión de burbuja Pb", "rs": "solubilidad Rs", "bo": "factor volumétrico Bo", "rho": "densidad ρo",
              "co": "compresibilidad Co", "mu_muerto": "viscosidad de crudo muerto", "mu_vivo": "viscosidad de crudo vivo"}


def _redactar_bitacora(m, sgg, tabla, seleccion, checks, representativa, eap_pobre, t_max_visc=160.0) -> str:
    """Texto técnico (en español) que justifica la selección de cada correlación basándose en la desviación."""
    L = [f"COTEJO PVT - muestra {m.id_muestra} ({m.arena}; {m.informe}). °API {m.api60:g}, Tyac {m.tyac:g} °F, "
         f"Pb lab {m.pb:g} psia, Rs lab {m.rs_flash:g} scf/STB, γg usado {sgg:g}."]
    for prop, corr in seleccion.items():
        g = tabla[tabla["propiedad"] == prop].sort_values("eap_sel_pct")
        mejor = g.iloc[0]
        otros = "; ".join(f"{r.nombre} {r.eap_sel_pct:.1f} %" for r in g.iloc[1:].itertuples())
        e = mejor.eap_sel_pct
        calidad = "BAJA (<10 %)" if e < 10 else "ACEPTABLE (10-25 %)" if e < eap_pobre else "POBRE (>25 %)"
        ventana = (f" [EAP en ventana operativa T ≤ {t_max_visc:g} °F; sobre todo el rango {mejor.eap_pct:.1f} %]"
                   if pd.notna(mejor.eap_op_pct) else "")
        t = (f"• {_ETIQ_PROP.get(prop, prop)}: se selecciona «{mejor.nombre}» por presentar el menor EAP = {e:.1f} %{ventana} "
             f"(sesgo {mejor.sesgo_pct:+.1f} %, n={mejor.n}); desviación {calidad}.")
        if otros:
            t += f" Alternativas descartadas: {otros}."
        if mejor.nota:
            t += f" Observación: {mejor.nota}."
        if mejor.correlacion == "LAB_INTERPOLACION":
            t += " Se adopta la interpolación directa de la tabla de laboratorio porque su error (validación cruzada) es menor que el de toda correlación."
        elif prop in ("mu_muerto", "mu_vivo") and (g["correlacion"] == "LAB_INTERPOLACION").any():
            t += " La interpolación de laboratorio quedó con mayor error que la correlación seleccionada."
        malos = g[(g["nota"].str.contains("incompleta", na=False))]
        for r in malos.itertuples():
            t += f" «{r.nombre}» queda excluida: {r.nota}."
        L.append(t)
    fallos = [c for c in checks if not c["ok"]]
    L.append("• Representatividad/consistencia del laboratorio: " + (
        f"CUMPLE {len(checks)}/{len(checks)} pruebas ({'; '.join(c['prueba'] for c in checks[:2])}…)." if not fallos else
        f"NO cumple {len(fallos)} de {len(checks)} pruebas: " + "; ".join(f"{c['prueba']} → {c['detalle']}" for c in fallos) +
        ". Use los datos de laboratorio con cautela."))
    return "\n".join(L)


# =====================================================================================
# 5. PERFIL PVT DE UN POZO (lo que consumen motor_nodal / calibracion / optimizador)
# =====================================================================================
@dataclass
class PerfilPVT:
    """
    Propiedades PVT calibradas de un pozo. Todos los métodos aceptan escalares o arreglos numpy.

    Anclaje: Pb, Rs_b y Bo_b se fijan en (Pb, Tyac); las correlaciones elegidas solo aportan la
    DEPENDENCIA con P y T (factores multiplicativos k = valor ancla / correlación en el ancla).
    """
    id_pozo: str
    origen: str                       # NIVEL_1_POZO | NIVEL_2_ARENA | NIVEL_3_SINTETICO
    descripcion_origen: str
    api: float
    sgg: float
    tyac_f: float
    p_estatica_psi: Optional[float]
    rgp_total: Optional[float]
    pb_psia: float
    rs_b: float
    bo_b: float
    sel: Dict[str, str]
    muestra: Optional[MuestraLab] = None
    lab_visc: Optional[LabViscosidad] = None
    usa_lab_mu_muerto: bool = False
    usa_lab_mu_vivo: bool = False
    cotejo: Optional[ResultadoCotejo] = None
    advertencias: List[str] = field(default_factory=list)
    _k_rs: float = 1.0
    _k_bo: float = 1.0
    _co_lab: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # ------------------------------------------------------------- propiedades básicas
    @property
    def saturado_en_yacimiento(self) -> bool:
        """True si P* ≤ Pb: hay gas libre en el yacimiento (usar Vogel/Bendakhlia en la IPR)."""
        return self.p_estatica_psi is not None and self.p_estatica_psi <= self.pb_psia

    def rs(self, p, t=None):
        """Rs(P,T) en scf/STB: Rs_b para P ≥ Pb; por debajo, correlación escalada al ancla."""
        t = self.tyac_f if t is None else t
        f = CORR_RS[self.sel["rs"]]
        r = np.minimum(self.rs_b, self._k_rs * f(p, self.sgg, t, self.api))
        r = np.where(np.asarray(p, float) >= self.pb_psia, self.rs_b, r)
        return _como_salida(np.maximum(r, 0.0), p)

    def co(self, p):
        """Compresibilidad (1/psi) del petróleo subsaturado: laboratorio si hay ECC; si no, De Ghetto."""
        if self._co_lab is not None:
            P, C = self._co_lab
            return _como_salida(np.interp(np.asarray(p, float), P, C), p)
        return _como_salida(co_de_ghetto(p, self.rs_b, self.tyac_f, self.sgg, self.api), p)

    def bo(self, p, t=None):
        """Bo(P,T) en bbl/STB (≈1.02-1.05 en extra-heavy oil fields)."""
        t = self.tyac_f if t is None else t
        p = np.asarray(p, float)
        f = CORR_BO[self.sel["bo"]]
        bo_sat = self._k_bo * f(self.rs(p, t), self.sgg, t, self.api)
        bo_sub = self.bo_b * np.exp(-self.co(np.maximum(p, self.pb_psia)) * (p - self.pb_psia))
        return _como_salida(np.where(p >= self.pb_psia, bo_sub, np.maximum(bo_sat, 1.0)), p)

    def rho_oil(self, p, t=None):
        """Densidad del petróleo (g/cm³) con balance de masa: (γo + 0.0002179·γg·Rs)/Bo."""
        return _como_salida(rho_balance_masa(self.bo(p, t), self.rs(p, t), self.sgg, self.api), p)

    def mu_muerto(self, t):
        if self.usa_lab_mu_muerto and self.lab_visc is not None:
            return _como_salida(np.vectorize(self.lab_visc.mu_muerto)(np.asarray(t, float)), t)
        corr = self.sel["mu_muerto"]
        return _como_salida(CORR_MU_MUERTO.get(corr, mu_muerto_kartoatmodjo)(t, self.api), t)

    def mu_oil(self, p, t):
        """
        Viscosidad del crudo VIVO (cP) a (P, T). Con laboratorio: interpolación de la tabla evaluada en
        max(P, Pb) (por debajo de Pb se mantiene μ(Pb): efecto menor del gas que escapa en crudo extrapesado).
        """
        p_a, t_a = np.broadcast_arrays(np.asarray(p, float), np.asarray(t, float))
        if self.usa_lab_mu_vivo and self.lab_visc is not None:
            f = np.vectorize(lambda pp, tt: self.lab_visc.mu_vivo(max(pp, self.pb_psia), tt))
            return _como_salida(f(p_a, t_a), p if np.ndim(p) else t)
        corr = self.sel["mu_vivo"]
        if corr == "LCR_DIRECTA":
            mu = mu_lcr(t_a, p_a, self.rs(p_a, t_a), self.api)
        else:
            dead = CORR_MU_MUERTO.get(corr.replace("CADENA_", ""), mu_muerto_kartoatmodjo)
            mu = _cadena_viscosidad_perfil(dead, self, p_a, t_a)
        return _como_salida(mu, p if np.ndim(p) else t)

    def propiedades(self, p, t=None) -> Dict[str, Any]:
        """Todas las propiedades del crudo (sin diluente ni agua) a (P, T)."""
        t = self.tyac_f if t is None else t
        rho = self.rho_oil(p, t)
        return dict(p_psia=p, t_f=t, pb_psia=self.pb_psia, rs=self.rs(p, t), bo=self.bo(p, t), rho_gcc=rho,
                    rho_lbft3=np.asarray(rho) * 62.428, co=self.co(p), mu_muerto_cp=self.mu_muerto(t),
                    mu_oil_cp=self.mu_oil(p, t))

    def mezcla_con_diluente(self, p, t, qo_bnpd: float, qdil_bpd: float, api_dil: float,
                            visc_dil_cp: Optional[float] = None) -> Dict[str, Any]:
        """Crudo + diluente (Lederer/Shu), fracción volumétrica x_d = Qd/(Qo+Qd) a nivel de tanque."""
        x_d = qdil_bpd / (qo_bnpd + qdil_bpd) if (qo_bnpd + qdil_bpd) > 0 else 0.0
        mu_o = self.mu_oil(p, t)
        rho_o = self.rho_oil(p, t)
        rho_d = sg_petroleo(api_dil)
        mu_d = visc_dil_cp if visc_dil_cp else estimar_visc_diluente(api_dil, float(np.mean(t)))
        mu_m, alpha = mezcla_lederer(mu_o, mu_d, x_d, float(np.mean(rho_o)), rho_d)
        rho_m = (1 - x_d) * np.asarray(rho_o) + x_d * rho_d
        return dict(x_diluente=x_d, mu_mezcla_cp=mu_m, mu_crudo_cp=mu_o, mu_diluente_cp=mu_d, alpha_shu=alpha,
                    rho_mezcla_gcc=rho_m, api_mezcla=api_desde_sg(float(np.mean(rho_m))))

    def resumen(self) -> Dict[str, Any]:
        return dict(id_pozo=self.id_pozo, origen=self.origen, detalle=self.descripcion_origen, api=self.api,
                    sgg=self.sgg, tyac_f=self.tyac_f, pb_psia=round(self.pb_psia, 1), rs_b=round(self.rs_b, 1),
                    bo_b=round(self.bo_b, 4), p_estatica=self.p_estatica_psi, rgp_total=self.rgp_total,
                    saturado_en_yacimiento=self.saturado_en_yacimiento,
                    mu_muerto_tyac_cp=round(float(self.mu_muerto(self.tyac_f)), 0),
                    mu_vivo_pb_tyac_cp=round(float(self.mu_oil(self.pb_psia, self.tyac_f)), 0),
                    seleccion=self.sel, usa_lab_visc=(self.usa_lab_mu_muerto, self.usa_lab_mu_vivo))


def _cadena_viscosidad_perfil(dead_fn, perfil: PerfilPVT, p, t):
    mu_d = dead_fn(t, perfil.api)
    mu_ob = mu_saturado_beggs_robinson(mu_d, perfil.rs(p, t))
    return mu_subsaturado_vb(mu_ob, p, perfil.pb_psia)


# =====================================================================================
# 6. RESOLVER: ÁRBOL DE RESPALDO DE 3 NIVELES
# =====================================================================================
def _norm(s: Any) -> str:
    return "" if s is None else " ".join(str(s).upper().split())


class ResolverPVT:
    """Decide el nivel de PVT de cada pozo, calibra y registra la decisión en la bitácora."""

    def __init__(self, db: BaseDatos, bitacora: Optional[Bitacora] = None) -> None:
        self.db = db
        self.bit = bitacora or obtener_bitacora()
        self._cache_cotejo: Dict[Tuple[str, float], ResultadoCotejo] = {}
        self._cotejo_documentado: set = set()

    # --------------------------------------------------------------- datos del pozo
    def _datos_pozo(self, id_pozo: str) -> Dict[str, Any]:
        db = self.db
        geo = db.leer_manual("geometria_pozo", {"id_pozo": id_pozo}) or {}
        flu = db.leer_manual("fluidos_pozo", {"id_pozo": id_pozo}) or {}
        cie = db.leer_tabla("cierre_mensual", "id_pozo=?", (id_pozo,), orden="fecha_corte DESC")
        rep = db.leer_tabla("reporte_estado", "id_pozo=?", (id_pozo,), orden="fecha_reporte DESC")
        p_est = geo.get("presion_estatica_psi")
        if p_est is None and len(cie):
            p_est = cie["p_estatica_psi"].iloc[0]
        if p_est is None and len(rep):
            p_est = rep["p_yac_psi"].iloc[0]
        rgp = cie["rgp_pcn_bn"].iloc[0] if len(cie) and pd.notna(cie["rgp_pcn_bn"].iloc[0]) else None
        return dict(arena=db.arena_de(id_pozo), tyac=geo.get("tyac_f"), p_est=p_est, rgp=rgp,
                    api=flu.get("api_crudo"), sgg=flu.get("sgg"), sgg_defecto="sgg" in flu.get("_defectos_usados", []))

    def _cotejo(self, m: MuestraLab, sgg: float) -> ResultadoCotejo:
        k = (m.id_muestra, round(sgg, 4))
        if k not in self._cache_cotejo:
            self._cache_cotejo[k] = cotejar_muestra(m, sgg, self.db.get_config("eap_pobre_pct"),
                                                    self.db.get_config("visc_t_max_ventana_f"))
        return self._cache_cotejo[k]

    # ------------------------------------------------------------------ API pública
    def resolver(self, id_pozo: str) -> PerfilPVT:
        d = self._datos_pozo(id_pozo)
        labs = self.db.listar_pvt_lab()
        arena = d["arena"]
        sgg = float(d["sgg"] if d["sgg"] is not None else self.db.get_config("sgg_defecto"))
        avisos: List[str] = []
        if d["sgg_defecto"] or d["sgg"] is None:
            avisos.append(f"γg no cargada: se usa el valor por defecto {sgg:g} (gas XHO >98 % CH4).")

        # ---- Nivel 1: muestra propia
        m1 = labs[labs["pozo_origen"].astype(str).str.upper() == id_pozo.upper()] if len(labs) else labs
        if len(m1):
            m = MuestraLab.desde_db(self.db, m1["id_muestra"].iloc[0])
            perfil = self._perfil_con_lab(id_pozo, d, m, sgg, "NIVEL_1_POZO",
                                          f"PVT propio del pozo (muestra {m.id_muestra}; {m.informe})", avisos)
            self.bit.decision(MOD, f"Pozo con muestra PVT propia — Propiedades generadas mediante: PVT propio de laboratorio "
                              f"[{m.id_muestra}].", id_pozo)
            self._registrar(perfil)
            return perfil

        # ---- Nivel 2: heredado de la arena
        if arena and len(labs):
            ma = labs[labs["arena"].map(_norm) == _norm(arena)]
            if len(ma):
                api_pozo = d["api"]
                if api_pozo is not None and len(ma) > 1:
                    ma = ma.iloc[[int((ma["api60"] - api_pozo).abs().argmin())]]
                m = MuestraLab.desde_db(self.db, ma["id_muestra"].iloc[0])
                perfil = self._perfil_con_lab(id_pozo, d, m, sgg, "NIVEL_2_ARENA",
                                              f"Heredado de Arena [{arena}] (muestra {m.id_muestra}, pozo {m.pozo_origen}; {m.informe})",
                                              avisos)
                self.bit.decision(MOD, f"Pozo sin muestra PVT propia — Propiedades generadas mediante: Heredado de Arena "
                                  f"[{arena}] (muestra {m.id_muestra}), ajustado por la temperatura de yacimiento del pozo "
                                  f"({perfil.tyac_f:g} °F).", id_pozo)
                self._registrar(perfil)
                return perfil

        # ---- Nivel 3: sintético XHO
        perfil = self._perfil_sintetico(id_pozo, d, sgg, labs, avisos)
        self._registrar(perfil)
        return perfil

    def resolver_todos(self) -> Dict[str, PerfilPVT]:
        out = {}
        for pz in self.db.listar_pozos()["id_pozo"]:
            try:
                out[pz] = self.resolver(pz)
            except DatosInsuficientes as e:
                self.bit.error(MOD, str(e), pz)
        return out

    # ------------------------------------------------------------ construcciones
    def _perfil_con_lab(self, id_pozo, d, m: MuestraLab, sgg_pozo: float, origen: str, desc: str,
                        avisos: List[str]) -> PerfilPVT:
        sgg = float(m.sgg) if m.sgg else sgg_pozo
        res = self._cotejo(m, sgg)
        sel = dict(res.seleccion)
        # Parámetros del pozo (si faltan se heredan de la muestra)
        tyac = float(d["tyac"]) if d["tyac"] is not None else m.tyac
        if d["tyac"] is None:
            avisos.append(f"Tyac del pozo no cargada: se usa la de la muestra ({m.tyac:g} °F).")
        if abs(tyac - m.tyac) > 10:
            avisos.append(f"Tyac del pozo ({tyac:g} °F) difiere >10 °F de la muestra ({m.tyac:g} °F): la herencia pierde representatividad.")
        api = float(d["api"]) if d["api"] is not None else m.api60
        if d["api"] is not None and abs(api - m.api60) > 1.5:
            avisos.append(f"°API del pozo ({api:g}) difiere >1.5 de la muestra ({m.api60:g}).")
        # Anclas ajustadas por T del pozo (razón de la correlación elegida entre T pozo y T lab)
        f_pb, f_rs, f_bo = CORR_PB[sel["pb"]], CORR_RS[sel["rs"]], CORR_BO[sel["bo"]]
        k_pb = float(f_pb(m.rs_flash, sgg, tyac, m.api60) / f_pb(m.rs_flash, sgg, m.tyac, m.api60))
        pb = m.pb * k_pb
        k_rs = m.rs_flash / float(f_rs(m.pb, sgg, m.tyac, m.api60))
        k_bo = m.bo_pb / float(f_bo(m.rs_flash, sgg, m.tyac, m.api60))
        bo_b = k_bo * float(f_bo(m.rs_flash, sgg, tyac, m.api60))
        lab = LabViscosidad(m)
        usa_m = sel.get("mu_muerto") == "LAB_INTERPOLACION" and lab.tiene_muerto
        usa_v = sel.get("mu_vivo") == "LAB_INTERPOLACION" and lab.tiene_vivo
        co = m._p("ECC").dropna(subset=["co_1_psi"]) if len(m.puntos) else pd.DataFrame()
        co_lab = (co["presion_psi"].to_numpy(float)[np.argsort(co["presion_psi"].to_numpy(float))],
                  co["co_1_psi"].to_numpy(float)[np.argsort(co["presion_psi"].to_numpy(float))]) if len(co) >= 2 else None
        if not usa_v and "mu_vivo" in sel:
            sel["mu_vivo"] = sel["mu_vivo"] if sel["mu_vivo"] != "LAB_INTERPOLACION" else PRIOR_SINTETICO["mu_vivo"]
        if not usa_m and sel.get("mu_muerto") == "LAB_INTERPOLACION":
            sel["mu_muerto"] = PRIOR_SINTETICO["mu_muerto"]
        sel["rho"] = f"BALANCE_{sel['bo']}"      # ρo siempre por balance de masa con el Bo anclado al laboratorio
        p = PerfilPVT(id_pozo=id_pozo, origen=origen, descripcion_origen=desc, api=api, sgg=sgg, tyac_f=tyac,
                      p_estatica_psi=d["p_est"], rgp_total=d["rgp"], pb_psia=float(pb), rs_b=float(m.rs_flash),
                      bo_b=float(bo_b), sel=sel, muestra=m, lab_visc=lab, usa_lab_mu_muerto=usa_m, usa_lab_mu_vivo=usa_v,
                      cotejo=res, advertencias=avisos, _k_rs=k_rs, _k_bo=k_bo, _co_lab=co_lab)
        if not res.representativa:
            p.advertencias.append("La muestra de laboratorio no supera todas las pruebas de consistencia (ver bitácora).")
        return p

    def _perfil_sintetico(self, id_pozo, d, sgg, labs: pd.DataFrame, avisos: List[str]) -> PerfilPVT:
        if d["tyac"] is None:
            raise DatosInsuficientes(
                f"{id_pozo}: sin muestra PVT para su arena y sin 'Temperatura de yacimiento (Tyac)'. "
                "Cargue Tyac (°F) en Geometría o una muestra PVT de laboratorio.")
        tyac = float(d["tyac"])
        api = d["api"]
        if api is None:
            api = float(self.db.get_config("api_defecto"))
            avisos.append(f"°API del crudo no cargado: se asume {api:g} °API (rango XHO 8-10). Cárguelo en Fluidos del pozo.")
        api = float(api)
        # Selección de correlaciones: EAP global sobre laboratorios de otras arenas, o prior fijo
        sel, detalle = dict(PRIOR_SINTETICO), "prior fijo para crudos extrapesados de extra-heavy oil fields"
        if len(labs):
            ts = []
            for idm in labs["id_muestra"]:
                m = MuestraLab.desde_db(self.db, idm)
                ts.append(self._cotejo(m, float(m.sgg) if m.sgg else sgg).tabla)
            glob = pd.concat(ts).groupby(["propiedad", "correlacion"])["eap_sel_pct"].mean().reset_index()

            def mejor(prop, excluir=()):
                g = glob[(glob["propiedad"] == prop) & ~glob["correlacion"].isin(("LAB_INTERPOLACION",) + tuple(excluir))]
                return g.loc[g["eap_sel_pct"].idxmin(), "correlacion"] if len(g) else None

            for prop in ("pb", "rs", "bo", "mu_muerto", "mu_vivo"):
                # El Bo de López-Castillo-Rojas está incompleto en la lámina (Bo<1): nunca se usa
                elegido = mejor(prop, excluir=("LOPEZ_CASTILLO_ROJAS",) if prop == "bo" else ())
                if elegido:
                    sel[prop] = elegido
            detalle = f"correlaciones elegidas por EAP promedio sobre {len(labs)} laboratorio(s) de otras arenas"
        sel["rho"] = f"BALANCE_{sel['bo']}"
        modo = str(self.db.get_config("pvt_nivel3_modo"))
        f_pb, f_rs, f_bo = CORR_PB[sel["pb"]], CORR_RS[sel["rs"]], CORR_BO[sel["bo"]]
        if modo == "RGP_LIMITADA" or d["p_est"] is None:
            if d["rgp"] is None:
                raise DatosInsuficientes(f"{id_pozo}: PVT sintético sin P* ni RGP. Cargue el Cierre mensual.")
            rs_b = float(min(d["rgp"], RANGOS_LCR["rs"][1]))
            pb = float(f_pb(rs_b, sgg, tyac, api))
            how = f"Rs = min(RGP {d['rgp']:g}, {RANGOS_LCR['rs'][1]}) = {rs_b:g} scf/STB → Pb por correlación"
        else:
            pb = float(d["p_est"])
            rs_b = float(f_rs(pb, sgg, tyac, api))
            how = f"yacimiento asumido SATURADO (Pb ≈ P* = {pb:g} psia) → Rs(Pb) por correlación"
            if d["rgp"] and d["rgp"] > 2 * rs_b:
                avisos.append(f"RGP total ({d['rgp']:g}) ≫ Rs en solución ({rs_b:.0f}): hay gas libre/espuma; el exceso no se disuelve.")
        bo_b = float(f_bo(rs_b, sgg, tyac, api))
        p = PerfilPVT(id_pozo=id_pozo, origen="NIVEL_3_SINTETICO",
                      descripcion_origen=f"Synthetic extra-heavy PVT ({detalle}; {how})", api=api, sgg=sgg, tyac_f=tyac,
                      p_estatica_psi=d["p_est"], rgp_total=d["rgp"], pb_psia=pb, rs_b=rs_b, bo_b=bo_b, sel=sel,
                      advertencias=avisos)
        self.bit.decision(MOD, f"Pozo sin muestra PVT propia — Propiedades generadas mediante: Synthetic extra-heavy PVT. {detalle}. "
                          f"Selección: " + ", ".join(f"{k}={NOMBRES.get(v.replace('CADENA_', '').replace('BALANCE_', ''), v)}"
                                                      for k, v in sel.items()) + f". {how}.", id_pozo)
        return p

    # --------------------------------------------------------------- bitácora
    def _registrar(self, p: PerfilPVT) -> None:
        if p.cotejo is not None and p.origen != "NIVEL_3_SINTETICO":
            if p.cotejo.id_muestra not in self._cotejo_documentado:      # el cotejo se documenta una vez por muestra
                self._cotejo_documentado.add(p.cotejo.id_muestra)
                self.bit.decision(MOD, p.cotejo.texto, p.id_pozo, detalle={"muestra": p.cotejo.id_muestra})
            else:
                self.bit.info(MOD, f"Usa el cotejo PVT de la muestra {p.cotejo.id_muestra} (documentado arriba en la bitácora).",
                              p.id_pozo)
        for a in p.advertencias:
            self.bit.aviso(MOD, a, p.id_pozo)
        if p.saturado_en_yacimiento:
            self.bit.info(MOD, f"P* ({p.p_estatica_psi:g}) ≤ Pb ({p.pb_psia:.0f}): yacimiento en/bajo saturación → "
                          "la IPR debe usar Vogel/Bendakhlia-Aziz (crudo espumante).", p.id_pozo)


# =====================================================================================
# 7. DEMO POR LÍNEA DE COMANDOS:  python motor_pvt.py [ruta_bd]
# =====================================================================================
if __name__ == "__main__":
    import sys
    bd = BaseDatos(sys.argv[1] if len(sys.argv) > 1 else None)
    res = ResolverPVT(bd)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 60)
    for pz, per in res.resolver_todos().items():
        print(f"\n{pz}: {per.descripcion_origen}")
        print({k: v for k, v in per.resumen().items() if k not in ("detalle", "id_pozo")})
    print("\n--- BITÁCORA (decisiones) ---")
    print(obtener_bitacora().a_texto(nivel_min="DECISION"))
