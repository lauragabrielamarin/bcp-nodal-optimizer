# -*- coding: utf-8 -*-
"""
motor_nodal.py
==============
Módulo 3 - Análisis nodal de pozos horizontales con BCP (nodo en la succión de la bomba).

    OFERTA   (IPR)  : Joshi (1988) para pozo horizontal + Vogel / Bendakhlia & Aziz (1989) cuando Pwf < Pb.
                      Si falta geometría (L, h, Kh, Kv) se usa el IP (bpd/psi) del Cierre Mensual.
    DEMANDA  (VLP)  : viscosidad de emulsión Pal & Rhodes (con inversión de fases), mezcla con diluente
                      (Lederer, vía motor_pvt), perfil térmico lineal Tyac → Tcabezal, fricción en el
                      espacio anular tubing-cabillas.
    SECUENCIA       : Pdescarga = Pwh + ΔPfricción + Phidrostática
                      PIP       = Pdescarga − ΔPbomba
                      Pwf       = PIP + gradiente × (TVD arena − TVD bomba)

CÓMO SE CIERRA EL BALANCE (bomba de desplazamiento positivo)
    Para unas RPM dadas la bomba entrega q = Fc · cap · RPM. Ese caudal tiene que venir del yacimiento, así que la
    IPR (invertida) da Pwf; de ahí PIP; la VLP da Pdescarga; y ΔPbomba = Pdescarga − PIP es un RESULTADO.
    El torque superficial se modela como  T = ΔP·Vrev/(2π·η) + k·T_viscoso(cabillas),  donde T_viscoso es el torque de
    Couette de la cabilla rotando en el fluido viscoso del tubing. En crudo extrapesado este término domina (en los
    wells of this field el torque medido de 600-1100 ft·lb es casi todo fricción viscosa, no ΔP de bomba), por lo que `k`
    se calibra contra el torque medido (`PozoNodal.calibrar_torque`).

SUPUESTOS (declarados; la bitácora avisa cuando se usan valores por defecto):
  * Flujo monofásico líquido en el tubing (gas libre despreciado; su efecto en la bomba queda dentro de Fc).
  * Fricción laminar newtoniana en anular concéntrico (Re>2100 → Blasius). Factor de corrección `factor_friccion_cabillas`.
  * Pal & Rhodes: μr = [1 + (φ/φ100)/(1.187 − φ/φ100)]^2.5 ; φ100 (fracción con μr=100) depende del esfuerzo de
    corte: valor por defecto 0.60 SIN VERIFICAR para estos crudos (ver `phi_100_pal_rhodes`).
  * Bendakhlia & Aziz (SPE 19823): q/qmax = [1 − V(Pwf/Pr) − (1−V)(Pwf/Pr)²]^n con V y n según el factor de recobro (o 3 pruebas);
    por defecto V=0.2, n=1 (= Vogel). Forma tomada de la tesis de Orocual (Ec. 2.11, que cita el artículo); el artículo original
    aún no se ha leído. Ajustar `ipr_V`, `ipr_exp_ba` si se tienen.

Unidades: psia, °F, ft, bpd, cP, g/cm³; torque en ft·lb.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from auditoria_log import Bitacora, obtener_bitacora
from base_datos import BaseDatos
from motor_pvt import (DatosInsuficientes, PerfilPVT, ResolverPVT, estimar_api_diluente, mezcla_lederer,
                       mu_muerto_beggs_robinson, sg_petroleo)

MOD = "motor_nodal"
PSI_FT_POR_GCC = 0.433527           # gradiente de 1 g/cm³ en psi/ft
BPD_A_M3S = 0.158987294928 / 86400.0
FT_A_M, IN_A_M = 0.3048, 0.0254
PA_A_PSI = 1.0 / 6894.757
FTLB_POR_NM = 0.7375621
K_HID = 6894.757e-6 / (2 * np.pi) * FTLB_POR_NM       # ft·lb por (psi·cc/rev) = 8.0937e-4
CC_REV_POR_BPD_RPM = 158987.294928 / 1440.0           # 110.4

CONFIG_NODAL: Dict[str, Tuple[float, str]] = {
    "radio_drenaje_ft": (1000.0, "Radio de drenaje equivalente r_eh para Joshi (ft). Poco sensible (logarítmico)."),
    "radio_pozo_ft": (0.354, "Radio del hoyo horizontal r_w (ft); 8-1/2\" = 0.354."),
    "relacion_kv_kh": (0.0, "Relación Kv/Kh del yacimiento (adimensional) para estimar Kv = relación × Kh cuando Kv no está cargado. 0 = sin definir (Joshi no se usa sin Kv). "
                            "Confirm with reservoir engineering: not assumed."),
    "ipr_fuente": ("AUTO", "AUTO (Joshi si hay geometría completa), JOSHI o IP_CIERRE."),
    "ipr_V": (0.2, "Bendakhlia & Aziz: coeficiente V (0.2 = Vogel). Depende del factor de recobro."),
    "ipr_exp_ba": (1.0, "Bendakhlia & Aziz: exponente n del corchete completo (1 = Vogel con V = 0.2; típico 0.9–1.4)."),
    "corte_agua_inversion": (0.65, "Fracción de agua a la que la emulsión pasa de agua-en-petróleo a petróleo-en-agua."),
    "phi_100_pal_rhodes": (0.60, "Pal & Rhodes: fracción de fase dispersa con viscosidad relativa = 100 (SIN VERIFICAR)."),
    "factor_friccion_cabillas": (1.0, "Multiplicador de la fricción anular (excentricidad, cuellos de cabilla, rotación)."),
    "eficiencia_mecanica_bcp": (0.85, "Eficiencia mecánica hidráulica→torque (pérdidas del estator/rotor y cabezal)."),
    "factor_torque_viscoso": (1.0, "k del torque viscoso de cabillas; se recalibra con el torque medido."),
    "diametro_tubing_defecto_in": (2.992, "ID del tubing si no se cargó (3-1/2\" 9.3 lb/ft = 2.992)."),
    "diametro_cabilla_defecto_in": (1.0, "OD de cabilla si no se cargó (pulgadas)."),
    "api_diluente_defecto": (50.0, "°API del field diluent (generic default 50 °API) si no se cargó ni se puede estimar."),
    "pwh_defecto_psi": (100.0, "Presión de cabezal si el REPORTE no la trae."),
    "n_segmentos_vlp": (30, "Segmentos de integración de la VLP."),
}


def cfg(db: BaseDatos, clave: str):
    """Lee un parámetro de CONFIG_NODAL (con su valor por defecto)."""
    ref = CONFIG_NODAL[clave][0]
    v = db.get_config(clave, ref)
    if isinstance(ref, str):
        return str(v)
    try:
        return type(ref)(float(v))
    except (TypeError, ValueError):
        return ref


def config_nodal(db: BaseDatos) -> Dict[str, Any]:
    return {k: cfg(db, k) for k in CONFIG_NODAL}


# =====================================================================================
# 1. FLUIDOS: emulsión Pal & Rhodes, mezcla con diluente
# =====================================================================================
def visc_agua_cp(t_f):
    """Viscosidad del agua (cP) a presión atmosférica (McCain)."""
    t = np.asarray(t_f, float)
    return np.exp(1.003 - 1.479e-2 * t + 1.982e-5 * t ** 2)


def pal_rhodes_relativa(phi, phi100: float = 0.60):
    """Pal & Rhodes (1989), J. Rheol. 33(7):1021-1045, Ec. (12): μr = [1 + (φ/φ100)/(1.187 − φ/φ100)]^2.492.
    Constantes verificadas contra el artículo original (1.187 y 2.492; da μr = 100.0 exacto en φ = φ100).
    φ100 = fracción de fase dispersa a la que μr = 100; el artículo lo da por sistema (0.32–0.705 en su Tabla IV)
    y exige medirlo. Válido para φ < 0.74 y sin inversión de fase. Se acota φ/φ100 < 1.15 para evitar la singularidad."""
    x = np.minimum(np.asarray(phi, float) / phi100, 1.15)
    return (1.0 + x / (1.187 - x)) ** 2.492


class ModeloFluido:
    """
    Propiedades del fluido del tubing (crudo + diluente + agua) a (P, T). La viscosidad del crudo vivo se
    precalcula en una malla (P, T) a partir de `PerfilPVT` para que la VLP sea rápida.
    """

    def __init__(self, perfil: PerfilPVT, tcab: float, tyac: float, sgw: float, phi100: float, corte_inv: float,
                 api_dil: float, visc_dil_cp: Optional[float] = None, t_visc_dil: Optional[float] = None,
                 p_max: float = 4000.0):
        self.perfil, self.sgw, self.phi100, self.corte_inv = perfil, sgw, phi100, corte_inv
        self.api_dil, self.rho_dil = api_dil, sg_petroleo(api_dil)
        self._visc_dil, self._t_visc_dil = visc_dil_cp, t_visc_dil
        t_lo, t_hi = min(tcab, tyac) - 15.0, max(tcab, tyac) + 15.0
        self._ps = np.linspace(max(perfil.pb_psia, 1.0), p_max, 12)
        self._ts = np.linspace(t_lo, t_hi, 10)
        pp, tt = np.meshgrid(self._ps, self._ts, indexing="ij")
        mu = np.asarray(perfil.mu_oil(pp.ravel(), tt.ravel()), float).reshape(pp.shape)
        self._lnmu = RegularGridInterpolator((self._ps, self._ts), np.log(mu), bounds_error=False, fill_value=None)

    def mu_crudo(self, p, t):
        p, t = np.broadcast_arrays(np.clip(np.asarray(p, float), self._ps[0], self._ps[-1]), np.asarray(t, float))
        out = np.exp(self._lnmu(np.stack([p, t], axis=-1).reshape(-1, 2)))
        return out.reshape(p.shape)

    def mu_diluente(self, t):
        if self._visc_dil and self._t_visc_dil:
            ref = max(float(mu_muerto_beggs_robinson(self._t_visc_dil, self.api_dil)), 0.2)
            return np.maximum(self._visc_dil * np.maximum(mu_muerto_beggs_robinson(t, self.api_dil), 0.2) / ref, 0.2)
        return np.maximum(mu_muerto_beggs_robinson(np.asarray(t, float), self.api_dil), 0.2)

    def propiedades(self, p, t, qo: float, qw: float, qd: float) -> Tuple[np.ndarray, np.ndarray]:
        """(μ emulsión cP, ρ mezcla g/cm³). qo, qw, qd = volúmenes de tanque (bpd) que circulan en esa sección."""
        p, t = np.broadcast_arrays(np.asarray(p, float), np.asarray(t, float))
        mu_o = self.mu_crudo(p, t)
        rho_o = np.asarray(self.perfil.rho_oil(p, t), float)
        x_d = qd / (qo + qd) if (qo + qd) > 0 and qd > 0 else 0.0
        if x_d > 0:
            mu_c, _ = mezcla_lederer(mu_o, self.mu_diluente(t), x_d, float(np.mean(rho_o)), self.rho_dil)
            rho_c = (1 - x_d) * rho_o + x_d * self.rho_dil
        else:
            mu_c, rho_c = mu_o, rho_o
        liq = qo + qd + qw
        phi_w = qw / liq if liq > 0 else 0.0
        if phi_w <= 1e-6:
            return np.asarray(mu_c, float), rho_c
        if phi_w <= self.corte_inv:     # agua dispersa en fase continua de petróleo
            mu = mu_c * pal_rhodes_relativa(phi_w, self.phi100)
        else:                           # inversión: petróleo disperso en agua
            mu = visc_agua_cp(t) * pal_rhodes_relativa(1.0 - phi_w, self.phi100)
        return np.asarray(mu, float), (1 - phi_w) * rho_c + phi_w * self.sgw


# =====================================================================================
# 2. VLP: fricción anular + hidrostática con perfil térmico
# =====================================================================================
def gradiente_friccion_anular(mu_cp, rho_gcc, q_bpd, d_tub_in, d_cab_in, factor: float = 1.0):
    """Gradiente de fricción (psi/ft) en el anular tubing-cabilla. Laminar concéntrico exacto; Re>2100 → Blasius."""
    D, d = d_tub_in * IN_A_M, d_cab_in * IN_A_M
    mu = np.asarray(mu_cp, float) * 1e-3
    q = max(q_bpd, 0.0) * BPD_A_M3S
    lam = 128.0 * mu * q / (np.pi * ((D ** 4 - d ** 4) - (D ** 2 - d ** 2) ** 2 / np.log(D / d)))
    dh = D - d
    v = q / (np.pi / 4 * (D ** 2 - d ** 2))
    re = np.asarray(rho_gcc, float) * 1000.0 * v * dh / np.maximum(mu, 1e-9)
    turb = 0.316 / np.maximum(re, 1.0) ** 0.25 * np.asarray(rho_gcc) * 1000.0 * v ** 2 / (2 * dh)
    g_pa_m = np.where(re > 2100, np.maximum(lam, turb), lam) * factor
    return g_pa_m * PA_A_PSI * FT_A_M, re


def torque_viscoso_ftlb(mu_l_pas_m: float, rpm: float, d_tub_in: float, d_cab_in: float) -> float:
    """Torque de Couette de la cabilla rotando:  T = 4π·ω·R1²R2²/(R2²−R1²) · ∫μ dL   (∫μ dL en Pa·s·m)."""
    r1, r2 = d_cab_in * IN_A_M / 2, d_tub_in * IN_A_M / 2
    omega = 2 * np.pi * rpm / 60.0
    return float(4 * np.pi * omega * (r1 ** 2 * r2 ** 2) / (r2 ** 2 - r1 ** 2) * mu_l_pas_m * FTLB_POR_NM)


@dataclass
class ResultadoVLP:
    p_descarga: float
    dp_friccion: float
    dp_hidrostatica: float
    mu_media_cp: float
    mu_l_pas_m: float          # ∫ μ dL (Pa·s·m), para el torque viscoso
    re_max: float
    t_bomba_f: float


# =====================================================================================
# 3. IPR
# =====================================================================================
@dataclass
class IPR:
    """
    J(skin) = mult · c_num / (f0 + bhl·skin)   [bpd/psi, petróleo de tanque]
    Joshi : c_num = 0.00708·Kh·h/(μ·Bo) ; f0 = ln[(a+√(a²−(L/2)²))/(L/2)] + (β h/L)·ln[β h/(rw(β+1))] ; bhl = β h/L
    Cierre: c_num = IP ; f0 = 1 ; bhl = 0
    Compuesta: lineal para Pwf ≥ Pb; Vogel/Bendakhlia-Aziz para Pwf < Pb. Con n = 1 la pendiente es continua en Pb;
    con n ≠ 1 el caudal es continuo pero la pendiente tiene un quiebre en Pb (B-A define la curva desde Pr, sin tramo lineal).
    """
    fuente: str
    c_num: float
    f0: float
    bhl: float
    pr: float
    pb: float
    V: float = 0.2
    n: float = 1.0
    skin: float = 0.0
    mult: float = 1.0

    @property
    def j(self) -> float:
        return self.mult * self.c_num / (self.f0 + self.bhl * self.skin)

    def _partes(self) -> Tuple[float, float, float]:
        """(Pb efectivo, q a Pb, qv de la rama bifásica)."""
        pb = min(self.pb, self.pr)
        qb = self.j * max(self.pr - pb, 0.0)
        qv = self.j * pb / (2.0 - self.V)       # pendiente −J en Pb cuando n = 1
        return pb, qb, qv

    def q(self, pwf):
        pwf = np.clip(np.asarray(pwf, float), 0.0, self.pr)
        pb, qb, qv = self._partes()
        x = pwf / pb
        q2 = qb + qv * np.maximum(1 - self.V * x - (1 - self.V) * x ** 2, 0.0) ** self.n
        q1 = self.j * (self.pr - pwf)
        return np.where(pwf >= pb, q1, q2)

    @property
    def qmax(self) -> float:
        return float(self.q(0.0))

    def pwf(self, q: float) -> float:
        """Pwf que produce q (nan si q ≥ qmax)."""
        if q <= 0:
            return float(self.pr)
        if q >= self.qmax:
            return float("nan")
        return float(brentq(lambda p: float(self.q(p)) - q, 0.0, self.pr, xtol=1e-4))

    def curva(self, n: int = 60) -> pd.DataFrame:
        p = np.linspace(0, self.pr, n)
        return pd.DataFrame({"pwf_psi": p, "qo_bnpd": self.q(p)})


def ip_formula_empresa(q: float, pwf: float, py: float) -> float:
    """
    IP as printed in the operator's monthly close report:
        IP = Qo / [ (P*/1.8)·(1 − 0.2·x) − 0.8·x² ],   x = Pwf/P*,   con Pwf = PIP.
    OJO: el término 0.8·x² NO está multiplicado por P*/1.8 (queda adimensional restando a algo en psi). Por eso difiere del IP de Vogel
    «puro» (= Qo·1.8 / [P*·(1 − 0.2x − 0.8x²)]). Se usa solo para comparar; el error está en el Cierre (confirmado): la IPR del programa usa Vogel con paréntesis completo.
    """
    x = pwf / py
    return q / ((py / 1.8) * (1.0 - 0.2 * x) - 0.8 * x * x)


def construir_ipr(db: BaseDatos, perfil: PerfilPVT, par: "ParametrosPozo", skin: float = 0.0,
                  mult: float = 1.0) -> IPR:
    pr, pb = float(par.p_est), float(perfil.pb_psia)
    V, n = cfg(db, "ipr_V"), cfg(db, "ipr_exp_ba")
    fuente = cfg(db, "ipr_fuente").upper()
    geo_ok = all(par.geo.get(k) for k in ("longitud_horizontal_ft", "espesor_neto_ft", "kh_md", "kv_md"))
    j_cierre = par.ip_cierre
    if fuente == "JOSHI" or (fuente == "AUTO" and geo_ok):
        if not geo_ok:
            raise DatosInsuficientes(f"{par.id_pozo}: Joshi requiere L, h, Kh y Kv (Geometría del pozo).")
        L, h = float(par.geo["longitud_horizontal_ft"]), float(par.geo["espesor_neto_ft"])
        kh, kv = float(par.geo["kh_md"]), float(par.geo["kv_md"])
        rw, reh = cfg(db, "radio_pozo_ft"), cfg(db, "radio_drenaje_ft")
        beta = float(np.sqrt(kh / kv))
        a = (L / 2) * np.sqrt(0.5 + np.sqrt(0.25 + (2 * reh / L) ** 4))
        if L / 2 >= 0.9 * reh:
            reh_nuevo = 1.05 * L / (2 * 0.9)
            par.avisos.append(f"Joshi: L/2 ({L / 2:g} ft) ≥ 0.9·r_eh ({reh:g} ft) está fuera de validez; se usa r_eh = {reh_nuevo:.0f} ft "
                              "(ajuste 'radio_drenaje_ft' con el área de drenaje real).")
            reh = reh_nuevo
        f0 = np.log((a + np.sqrt(a ** 2 - (L / 2) ** 2)) / (L / 2)) + (beta * h / L) * np.log(beta * h / (rw * (beta + 1)))
        mu = float(perfil.mu_oil(max(pr, pb), par.tyac))
        bo = float(perfil.bo(max(pr, pb), par.tyac))
        ipr = IPR("JOSHI", 0.00708 * kh * h / (mu * bo), float(f0), beta * h / L, pr, pb, V, n, skin, mult)
        if j_cierre and not 0.33 <= ipr.j / j_cierre <= 3.0:
            par.avisos.append(f"IP de Joshi ({ipr.j:.3f} bpd/psi) difiere >3× del IP del Cierre ({j_cierre:g}): revise Kh, h, L "
                              "o el μ del crudo; se puede calibrar con 'skin'.")
        return ipr
    # Método de la empresa : Vogel con Qo disponible (Cierre col. E), PIP (col. R) y P* (col. S):
    #   Qo máx = Qo / (1 − 0.2·x − 0.8·x²), x = PIP/P*;  IP = Qo máx · 1.8 / P*.
    # Reproduce exactamente las columnas 'Qo max' y 'Potencial' del Cierre. La columna 'IP' impresa sale de ip_formula_empresa() (paréntesis distinto).
    q_d, pip_c = par.qo_disp_cierre, par.pip_cierre
    if q_d and pip_c and 0 < pip_c < pr:
        x = pip_c / pr
        j_v = q_d / (1.0 - 0.2 * x - 0.8 * x * x) * 1.8 / pr
        j_emp = ip_formula_empresa(q_d, pip_c, pr)
        par.avisos.append(f"IPR por Vogel con datos del Cierre (Qo {q_d:g}, PIP {pip_c:g} [{par.pip_cierre_fuente}], P* {pr:g}): IP = {j_v:.3f} bpd/psi"
                          + (f". Con la fórmula del Cierre de la empresa (paréntesis tal como la imprimen) el IP da {j_emp:.3f}"
                             f" (impreso: {j_cierre:g}); difiere del Vogel completo porque el término 0.8·x² no se multiplica por P*/1.8. "
                             "The error está en el cálculo del IP del Cierre; la IPR del programa usa el Vogel completo, que es el correcto."
                             if j_cierre and abs(j_v / j_cierre - 1) > 0.15 else "."))
        return IPR("VOGEL_CIERRE", float(j_v), 1.0, 0.0, pr, pb, V, n, 0.0, mult)
    if not j_cierre:
        raise DatosInsuficientes(f"{par.id_pozo}: sin geometría completa ni IP en el Cierre Mensual: no hay IPR.")
    par.avisos.append("IPR de respaldo: IP del Cierre Mensual (falta geometría L, h, Kh, Kv para Joshi).")
    return IPR("IP_CIERRE", float(j_cierre), 1.0, 0.0, pr, pb, V, n, 0.0, mult)


# =====================================================================================
# 4. PARÁMETROS DEL POZO (todo lo que se lee de la BD)
# =====================================================================================
def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return None if np.isnan(x) else x
    except (TypeError, ValueError):
        return None


@dataclass
class ParametrosPozo:
    id_pozo: str
    arena: Optional[str]
    p_est: float
    tyac: float
    tcab: float
    pwh: float
    bsw: float
    tvd_bomba: float
    md_bomba: float
    tvd_arena: float
    d_tub_in: float
    d_cab_in: float
    cap_bpd_rpm: float
    vrev_cc: float
    marca: Optional[str]
    modelo: Optional[str]
    fecha_activacion: Optional[str]
    rpm_min: float
    rpm_max: float
    dp_max_bomba: Optional[float]
    torque_max_bomba: Optional[float]
    torque_max_cabilla: Optional[float]
    qdil: float
    inyeccion: str
    api_dil: float
    visc_dil: Optional[float]
    t_visc_dil: Optional[float]
    sgw: float
    ip_cierre: Optional[float]
    rpm_actual: Optional[float]
    torque_medido: Optional[float]
    pwf_optima_empresa: Optional[float]
    geo: Dict[str, Any] = field(default_factory=dict)
    avisos: List[str] = field(default_factory=list)
    faltantes: List[str] = field(default_factory=list)
    qo_disp_cierre: Optional[float] = None   # Cierre col. E: Qo producción disponible (BPD)
    pip_cierre: Optional[float] = None       # Cierre col. R: PIP (lpc)
    pip_cierre_fuente: str = "no indicada"   # Cierre cols. SENSOR / NIVEL: la marca 'x' dice de dónde viene el PIP


def _marcado(v) -> bool:
    return str(v).strip().lower() in ("x", "1", "1.0", "si", "sí", "true")


def _fuente_pip_cierre(cie: Dict[str, Any]) -> str:
    """Columnas SENSOR / NIVEL del Cierre: la 'x' marca de dónde sale el PIP (sensor de fondo o registro de nivel)."""
    sen, niv = _marcado(cie.get("sensor")), _marcado(cie.get("nivel"))
    if sen and not niv:
        return "sensor de fondo"
    if niv and not sen:
        return "registro de nivel"
    return "no indicada" if not (sen or niv) else "sensor y nivel (ambos marcados)"


def cargar_parametros(db: BaseDatos, id_pozo: str, perfil: Optional[PerfilPVT] = None) -> ParametrosPozo:
    """Reúne datos del pozo desde la BD. Lanza DatosInsuficientes solo si falta lo imprescindible."""
    geo = db.leer_manual("geometria_pozo", {"id_pozo": id_pozo}) or {}
    flu = db.leer_manual("fluidos_pozo", {"id_pozo": id_pozo}) or {}
    bomba = db.bomba_actual(id_pozo) or {}
    cat = (db.leer_manual("catalogo_bomba", {"marca": bomba.get("marca"), "modelo": bomba.get("modelo")})
           if bomba.get("marca") else None) or {}
    rep = db.leer_tabla("reporte_estado", "id_pozo=?", (id_pozo,), orden="fecha_reporte DESC")
    cie = db.leer_tabla("cierre_mensual", "id_pozo=?", (id_pozo,), orden="fecha_corte DESC")
    rep = rep.iloc[0].to_dict() if len(rep) else {}
    cie = cie.iloc[0].to_dict() if len(cie) else {}
    av: List[str] = []
    rel_kvkh = cfg(db, "relacion_kv_kh")
    if rel_kvkh > 0 and geo.get("kh_md") and not geo.get("kv_md"):
        geo = dict(geo)
        geo["kv_md"] = float(geo["kh_md"]) * rel_kvkh
        av.append(f"Kv ASUMIDO = {rel_kvkh:g} × Kh = {geo['kv_md']:.0f} md (relación Kv/Kh de Configuración, no medida).")
    falt: List[str] = []

    cap = _f(bomba.get("cap_bcp_bpd_rpm")) or _f(cat.get("desplazamiento_bpd_rpm"))
    if not cap:
        raise DatosInsuficientes(f"{id_pozo}: sin bomba instalada o sin desplazamiento (bpd/rpm). Cárguelo en Catálogo de bombas.")
    vrev = _f(cat.get("desplazamiento_cc_rev")) or cap * CC_REV_POR_BPD_RPM
    p_est = _f(geo.get("presion_estatica_psi")) or _f(cie.get("p_estatica_psi")) or _f(rep.get("p_yac_psi"))
    tyac = _f(geo.get("tyac_f")) or (perfil.tyac_f if perfil else None)
    if p_est is None:
        raise DatosInsuficientes(f"{id_pozo}: falta la presión estática del yacimiento.")
    if tyac is None:
        raise DatosInsuficientes(f"{id_pozo}: falta la temperatura de yacimiento.")
    tcab = _f(geo.get("tcabezal_f")) or _f(rep.get("t_linea_f"))
    if tcab is None:
        tcab = 85.0
        av.append("Temperatura de cabezal no cargada: se asume 85 °F.")
    tvd_b = _f(geo.get("tvd_bomba_ft")) or _f(rep.get("prof_bb_tvd_ft"))
    if tvd_b is None:
        raise DatosInsuficientes(f"{id_pozo}: falta la profundidad TVD de la bomba.")
    md_b = _f(geo.get("md_bomba_ft"))
    if md_b is None:
        md_b = tvd_b
        av.append("MD de la bomba no cargado: se asume MD = TVD (tramo vertical hasta la bomba).")
        falt.append("md_bomba_ft")
    tvd_a = _f(geo.get("tvd_arena_ft"))
    if tvd_a is None:
        tvd_a = tvd_b
        av.append("TVD de la arena no cargado: se asume TVD arena = TVD bomba (Pwf = PIP).")
        falt.append("tvd_arena_ft")
    d_tub, d_cab = _f(geo.get("diametro_interno_tubing_in")), _f(geo.get("diametro_cabilla_in"))
    if d_tub is None:
        d_tub = cfg(db, "diametro_tubing_defecto_in")
        av.append(f"ID del tubing no cargado: se asume {d_tub:g} in.")
        falt.append("diametro_interno_tubing_in")
    if d_cab is None:
        d_cab = cfg(db, "diametro_cabilla_defecto_in")
        av.append(f"Diámetro de cabilla no cargado: se asume {d_cab:g} in.")
        falt.append("diametro_cabilla_in")
    pwh = _f(rep.get("p_cabezal_psi"))
    if pwh is None:
        pwh = cfg(db, "pwh_defecto_psi")
        av.append(f"Presión de cabezal no reportada: se asume {pwh:g} psi.")
    bsw = _f(rep.get("bsw_pct"))
    bsw = (bsw if bsw is not None else (_f(cie.get("ays_pct")) or 0.0)) / 100.0
    qdil = _f(flu.get("caudal_diluente_bpd")) or 0.0
    iny = flu.get("punto_inyeccion_diluente")
    if qdil > 0 and not iny:
        iny = "FONDO"
        av.append("Punto de inyección del diluente no especificado: se asume FONDO (la bomba maneja la mezcla).")
        falt.append("punto_inyeccion_diluente")
    iny = str(iny or "NINGUNO").upper()
    api_dil = _f(flu.get("api_diluente"))
    if api_dil is None and qdil > 0:
        api_campo = cfg(db, "api_diluente_defecto")
        if api_campo and api_campo > 0:
            # °API of the field diluent (user-supplied): prevalece sobre la estimación por balance
            api_dil = api_campo
            av.append(f"°API del diluente = {api_dil:g} (valor de campo de Configuración, igual para todos los pozos); su viscosidad se estima con correlación hasta tener el dato.")
        else:
            pr_ = db.leer_tabla("pruebas_pozo", "id_pozo=? AND api_mezcla IS NOT NULL AND qo_bnpd IS NOT NULL", (id_pozo,),
                                orden="fecha DESC")
            api_c = _f(flu.get("api_crudo")) or (perfil.api if perfil else None)
            if len(pr_) and api_c:
                api_dil = estimar_api_diluente(float(pr_["api_mezcla"].iloc[0]), api_c, float(pr_["qo_bnpd"].iloc[0]),
                                               float(pr_["qdil_bdnpd"].iloc[0] or qdil))
                if api_dil:
                    av.append(f"°API del diluente no cargado: estimado por balance con el VOX ≈ {api_dil:.0f} °API (orientativo).")
            if api_dil is None:
                api_dil = 42.0
                av.append("°API del diluente no cargado: se asume 42.")
        falt.append("viscosidad_diluente")
    rpm_min = _f(cat.get("rpm_min")) or db.get_config("rpm_min_vfd")
    rpm_max = _f(cat.get("rpm_max")) or db.get_config("rpm_max_vfd")
    tq_b, tq_c = _f(cat.get("torque_max_bomba_ftlb")), _f(geo.get("torque_max_cabilla_ftlb"))
    dp_max = _f(cat.get("delta_p_max_psi"))
    for val, nom in ((dp_max, "ΔP máximo del estator"), (tq_c, "torque máximo de cabilla")):
        if val is None:
            falt.append(nom)
            av.append(f"Falta {nom}: ese candado NO puede evaluarse (cárguelo antes de aplicar RPM).")
    return ParametrosPozo(
        id_pozo=id_pozo, arena=db.arena_de(id_pozo), p_est=p_est, tyac=tyac, tcab=tcab, pwh=pwh, bsw=min(max(bsw, 0.0), 0.95),
        tvd_bomba=tvd_b, md_bomba=md_b, tvd_arena=tvd_a, d_tub_in=d_tub, d_cab_in=d_cab, cap_bpd_rpm=cap, vrev_cc=vrev,
        marca=bomba.get("marca"), modelo=bomba.get("modelo"), fecha_activacion=bomba.get("fecha_activacion"),
        rpm_min=float(rpm_min), rpm_max=float(rpm_max), dp_max_bomba=dp_max, torque_max_bomba=tq_b, torque_max_cabilla=tq_c,
        qdil=qdil, inyeccion=iny, api_dil=float(api_dil or cfg(db, "api_diluente_defecto")),
        visc_dil=_f(flu.get("visc_diluente_cp")), t_visc_dil=_f(flu.get("temp_visc_diluente_f")),
        sgw=_f(flu.get("sgw")) or float(db.get_config("sgw_defecto")), ip_cierre=_f(cie.get("ip_bpd_psi")),
        rpm_actual=_f(rep.get("rpm_actual")) or _f(rep.get("rpm_operacion")), torque_medido=_f(rep.get("torque_lbft")),
        pwf_optima_empresa=_f(rep.get("pwf_optima_psi")) or _f(cie.get("p_opt_psi")), geo=geo, avisos=av, faltantes=falt,
        qo_disp_cierre=_f(cie.get("qo_disp_bpd")), pip_cierre=_f(cie.get("pip_psi")),
        pip_cierre_fuente=_fuente_pip_cierre(cie))


# =====================================================================================
# 5. POZO NODAL: ensambla IPR + VLP + bomba
# =====================================================================================
class PozoNodal:
    """Modelo nodal de un pozo. `simular(rpm)` devuelve el punto de operación completo."""

    def __init__(self, db: BaseDatos, par: ParametrosPozo, perfil: PerfilPVT, fc: float, skin: float = 0.0,
                 mult: float = 1.0, bitacora: Optional[Bitacora] = None):
        self.db, self.par, self.perfil, self.fc = db, par, perfil, float(fc)
        self.bit = bitacora or obtener_bitacora()
        self.ipr = construir_ipr(db, perfil, par, skin, mult)
        self.fluido = ModeloFluido(perfil, par.tcab, par.tyac, par.sgw, cfg(db, "phi_100_pal_rhodes"),
                                   cfg(db, "corte_agua_inversion"), par.api_dil, par.visc_dil, par.t_visc_dil)
        self.eta = cfg(db, "eficiencia_mecanica_bcp")
        self.k_torque = cfg(db, "factor_torque_viscoso")
        self.f_fric = cfg(db, "factor_friccion_cabillas")
        self.n_seg = int(cfg(db, "n_segmentos_vlp"))
        self.hz_por_rpm = 1.0 / float(db.get_config("rpm_por_hz"))

    # --------------------------------------------------------------------- VLP
    def vlp(self, q_tub: float, qo: float, qw: float, qd_tub: float, pwh: Optional[float] = None) -> ResultadoVLP:
        """Integra desde el cabezal hasta la bomba: Pdescarga = Pwh + ΔPfricción + Phidrostática."""
        par = self.par
        pwh = par.pwh if pwh is None else pwh
        n = self.n_seg
        md = np.linspace(0.0, par.md_bomba, n + 1)
        tvd = md * (par.tvd_bomba / par.md_bomba)
        tv_ref = max(par.tvd_arena, par.tvd_bomba)
        temp = par.tcab + (par.tyac - par.tcab) * tvd / tv_ref          # perfil lineal Tcabezal → Tyac
        p, dpf, dph, mul, remax = pwh, 0.0, 0.0, 0.0, 0.0
        for i in range(n):
            dmd, dtvd, tm = md[i + 1] - md[i], tvd[i + 1] - tvd[i], 0.5 * (temp[i] + temp[i + 1])
            p_it = p
            for _ in range(2):                                          # predictor-corrector
                mu, rho = self.fluido.propiedades(p_it, tm, qo, qw, qd_tub)
                gf, re = gradiente_friccion_anular(mu, rho, q_tub, par.d_tub_in, par.d_cab_in, self.f_fric)
                dp_h, dp_f = float(rho) * PSI_FT_POR_GCC * dtvd, float(gf) * dmd
                p_it = p + 0.5 * (dp_h + dp_f)
            p += dp_h + dp_f
            dpf, dph = dpf + dp_f, dph + dp_h
            mul += float(mu) * 1e-3 * dmd * FT_A_M
            remax = max(remax, float(re))
        return ResultadoVLP(p_descarga=float(p), dp_friccion=float(dpf), dp_hidrostatica=float(dph),
                            mu_media_cp=mul / (par.md_bomba * FT_A_M) * 1e3, mu_l_pas_m=mul, re_max=remax,
                            t_bomba_f=float(temp[-1]))

    # ---------------------------------------------------------------- torque
    def torque(self, dp_bomba: float, rpm: float, mu_l: float) -> Dict[str, float]:
        par = self.par
        t_hid = max(dp_bomba, 0.0) * par.vrev_cc * K_HID / self.eta
        t_vis = self.k_torque * torque_viscoso_ftlb(mu_l, rpm, par.d_tub_in, par.d_cab_in)
        return dict(torque_ftlb=t_hid + t_vis, torque_hidraulico=t_hid, torque_viscoso=t_vis)

    # -------------------------------------------------------- punto de operación
    def simular(self, rpm: float, fc: Optional[float] = None) -> Dict[str, Any]:
        """Punto de operación para unas RPM: IPR⁻¹ → Pwf, PIP, VLP → Pdescarga, ΔPbomba, torque."""
        par, perfil = self.par, self.perfil
        fc = self.fc if fc is None else fc
        q_pump = fc * par.cap_bpd_rpm * rpm
        fondo = par.inyeccion == "FONDO" and par.qdil > 0
        qd = par.qdil if fondo else 0.0
        q_res = max(q_pump - qd, 0.0)
        fw = par.bsw
        wor = fw / (1 - fw) if fw < 1 else 0.0
        bo = float(perfil.bo_b)
        for _ in range(3):
            qo = q_res / (bo + wor)
            pwf = self.ipr.pwf(qo)
            agota = not np.isfinite(pwf)
            if agota:
                pwf = 0.0
            rho_res = (1 - fw) * float(perfil.rho_oil(max(pwf, 1.0), par.tyac)) + fw * par.sgw
            pip = pwf - rho_res * PSI_FT_POR_GCC * (par.tvd_arena - par.tvd_bomba)
            bo = float(perfil.bo(max(pip, 1.0), par.tyac))
        qw = qo * wor
        vlp = self.vlp(q_pump, qo, qw, qd)
        dp = vlp.p_descarga - pip
        tq = self.torque(dp, rpm, vlp.mu_l_pas_m)
        return dict(rpm=rpm, hz=rpm * self.hz_por_rpm, fc=fc, q_teorico_bpd=par.cap_bpd_rpm * rpm, q_bomba_bpd=q_pump,
                    qo_bnpd=qo, qw_bapd=qw, qdil_bpd=qd, qliq_tanque=qo + qw + par.qdil, pwf_psi=pwf, pip_psi=pip,
                    p_descarga_psi=vlp.p_descarga, dp_friccion_psi=vlp.dp_friccion, dp_hidrostatica_psi=vlp.dp_hidrostatica,
                    dp_bomba_psi=dp, mu_media_cp=vlp.mu_media_cp, re_max=vlp.re_max, bo=bo, agota_yacimiento=agota,
                    t_bomba_f=vlp.t_bomba_f, **tq)

    def curva_operacion(self, rpms) -> pd.DataFrame:
        return pd.DataFrame([self.simular(float(r)) for r in rpms])

    # ------------------------------------------- estimación INDIRECTA de Pwf
    def estimar_pwf_desde_torque(self, rpm: float, qo: float, qw: float, qd: float, torque_med: float,
                                 pwh: Optional[float] = None) -> Dict[str, Any]:
        """
        Ruta B (sin sensor): ΔPbomba a partir del torque medido, PIP = Pdescarga − ΔP, Pwf = PIP + g·ΔTVD.
        Requiere k_torque calibrado (el torque viscoso de cabillas domina en crudo extrapesado).
        """
        par = self.par
        q_tub = (qo * float(self.perfil.bo_b) + qw) + (qd if par.inyeccion == "FONDO" else 0.0)
        v = self.vlp(q_tub, qo, qw, qd if par.inyeccion == "FONDO" else 0.0, pwh)
        t_vis = self.k_torque * torque_viscoso_ftlb(v.mu_l_pas_m, rpm, par.d_tub_in, par.d_cab_in)
        dp = (torque_med - t_vis) * self.eta / (par.vrev_cc * K_HID)
        pip = v.p_descarga - dp
        rho = (1 - par.bsw) * float(self.perfil.rho_oil(max(pip, 1.0), par.tyac)) + par.bsw * par.sgw
        pwf = pip + rho * PSI_FT_POR_GCC * (par.tvd_arena - par.tvd_bomba)
        ok = dp > 0 and (par.dp_max_bomba is None or dp <= par.dp_max_bomba * 1.05)
        return dict(dp_bomba_psi=dp, pip_psi=pip, pwf_psi=pwf, p_descarga_psi=v.p_descarga, torque_viscoso=t_vis,
                    plausible=bool(ok))

    def calibrar_torque(self, rpm: Optional[float] = None, torque_med: Optional[float] = None) -> Dict[str, Any]:
        """
        Ajusta k (torque viscoso) para que el torque modelado en las RPM actuales iguale al torque medido.
        k fuera de [0.2, 20] indica que el modelo de viscosidad/fricción no representa el pozo: se avisa.
        """
        par = self.par
        rpm = rpm or par.rpm_actual
        torque_med = torque_med or par.torque_medido
        if not rpm or not torque_med:
            return dict(calibrado=False, k=self.k_torque, motivo="sin RPM o torque medido")
        self.k_torque = cfg(self.db, "factor_torque_viscoso")
        s = self.simular(rpm)
        t_vis0 = s["torque_viscoso"] / self.k_torque if self.k_torque else 0.0
        if t_vis0 <= 0:
            return dict(calibrado=False, k=self.k_torque, motivo="torque viscoso modelado nulo")
        k = (torque_med - s["torque_hidraulico"]) / t_vis0
        ok = 0.2 <= k <= 20
        self.k_torque = float(np.clip(k, 0.2, 100.0))
        if not ok:
            self.bit.aviso(MOD, f"Calibración de torque: k={k:.2f} fuera de [0.2, 20] (torque medido {torque_med:g}, "
                           f"hidráulico modelado {s['torque_hidraulico']:.0f}, viscoso modelado {t_vis0:.0f} ft·lb). "
                           "El torque medido supera con holgura al modelado: probable fricción mecánica cabilla-tubing "
                           "(pozo desviado/horizontal) o viscosidad subestimada. k se usa como factor empírico de "
                           "escalamiento con las RPM; verifique la lectura de torque.", par.id_pozo)
        else:
            self.bit.info(MOD, f"Torque viscoso calibrado: k = {k:.2f} (torque medido {torque_med:g} ft·lb a {rpm:g} RPM).",
                          par.id_pozo)
        return dict(calibrado=True, k=self.k_torque, k_crudo=float(k), en_rango=ok)


# =====================================================================================
# 6. FÁBRICA
# =====================================================================================
class MotorNodal:
    """Punto de entrada: arma el `PozoNodal` de un pozo (resuelve el PVT, lee la BD, construye la IPR)."""

    def __init__(self, db: BaseDatos, bitacora: Optional[Bitacora] = None):
        self.db, self.bit = db, bitacora or obtener_bitacora()
        self.pvt = ResolverPVT(db, self.bit)

    def preparar(self, id_pozo: str, fc: float, skin: float = 0.0, mult: float = 1.0,
                 calibrar_torque: bool = True) -> PozoNodal:
        perfil = self.pvt.resolver(id_pozo)
        par = cargar_parametros(self.db, id_pozo, perfil)
        pozo = PozoNodal(self.db, par, perfil, fc, skin, mult, self.bit)
        for a in par.avisos:
            self.bit.aviso(MOD, a, id_pozo)
        if calibrar_torque:
            pozo.calibrar_torque()
        return pozo


if __name__ == "__main__":
    import sys
    bd = BaseDatos(sys.argv[1] if len(sys.argv) > 1 else None)
    for pz in bd.listar_pozos()["id_pozo"]:
        try:
            p = MotorNodal(bd).preparar(pz, fc=0.8)
            s = p.simular(p.par.rpm_actual or 150)
            print(pz, {k: round(float(v), 1) for k, v in s.items() if k in ("rpm", "qo_bnpd", "pwf_psi", "pip_psi", "p_descarga_psi",
                                                                            "dp_bomba_psi", "torque_ftlb")})
        except DatosInsuficientes as e:
            print(pz, "→", e)
