# -*- coding: utf-8 -*-
"""
calibracion_fc.py
=================
Módulo 4 - Calibración dinámica del desgaste de la bomba (Factor Fc) y del daño de la IPR.

DEFINICIÓN DE Fc
    q_bomba = Fc · cap · RPM          q_bomba = qo·Bo + qw + qdil(si se inyecta al fondo)   [bpd a condiciones de bomba]
    Fc agrupa eficiencia volumétrica (deslizamiento por desgaste del elastómero, gas) y pérdidas mecánicas.
    Nota: el "%EFIC" del REPORTE equivale a qo_tanque / (cap·RPM) (se verificó con los 6 pozos: 126.72/(1.88·180)=0.374≈0.38);
    NO incluye agua ni diluente, por lo que Fc ≥ %EFIC. Esa conversión se hace en la Ruta B.

CRUCE TEMPORAL (regla de negocio): nunca se mezcla una prueba vieja con una bomba nueva.
  Ruta A  Hay pruebas FÍSICAS (tanque/VOX; no estimadas) posteriores a la FECHA ACTIVACION de la bomba ACTUAL y con su
          mismo desplazamiento. Regresión no lineal (scipy.optimize.least_squares) sobre el error relativo; se comparan
          tres modelos (última prueba / constante / desgaste exponencial Fc0·exp(−k·t)) y se elige el de menor EAP.
          Se exige EAP < `eap_objetivo_fc_pct` (5 %).
  Ruta B  Bomba recién instalada sin prueba física posterior: Fc derivado de PBA ACTUAL BNPD / %EFIC del REPORTE (si es
          plausible) o Fc inicial de bomba nueva (0.875). Se marca:
          "Bomba recién instalada — pendiente primera prueba física de campo".
  Diagnóstico histórico: Fc de cada prueba pasada con la bomba que realmente estaba instalada (curva de desgaste).

Dependencias: numpy, pandas, scipy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from auditoria_log import Bitacora, obtener_bitacora
from base_datos import BaseDatos
from motor_nodal import (MotorNodal, ParametrosPozo, PozoNodal, PSI_FT_POR_GCC, cargar_parametros, construir_ipr)
from motor_pvt import DatosInsuficientes, PerfilPVT

MOD = "calibracion_fc"
ETIQUETA_BOMBA_NUEVA = "Bomba recién instalada — pendiente primera prueba física de campo"


# ------------------------------------------------------------------------------------
@dataclass
class ResultadoFc:
    id_pozo: str
    fc: float
    ruta: str                       # RUTA_A_PRUEBA_FISICA | RUTA_B_REPORTE | RUTA_B_BOMBA_NUEVA
    modelo: str                     # ULTIMA_PRUEBA | CONSTANTE | DESGASTE_EXP | REPORTE | DEFECTO
    eap_pct: Optional[float]        # EAP del modelo contra la ÚLTIMA prueba física (criterio < 5 %)
    n_datos: int
    cumple_eap: Optional[bool]
    etiqueta_ui: str                # texto de aviso para la interfaz ('' si no aplica)
    bomba: str
    fecha_activacion: Optional[str]
    parametros: Dict[str, float] = field(default_factory=dict)
    skin: float = 0.0
    mult_ip: float = 1.0
    ipr_calibrada: bool = False
    detalle: pd.DataFrame = field(default_factory=pd.DataFrame)
    mensajes: List[str] = field(default_factory=list)


def _fecha(x) -> Optional[pd.Timestamp]:
    try:
        t = pd.to_datetime(x)
        return None if pd.isna(t) else t
    except Exception:
        return None


def _hoy(db: BaseDatos, id_pozo: str) -> pd.Timestamp:
    """Fecha de referencia = fecha del último REPORTE del pozo (o la fecha del sistema)."""
    r = db.leer_tabla("reporte_estado", "id_pozo=?", (id_pozo,), orden="fecha_reporte DESC")
    return (_fecha(r["fecha_reporte"].iloc[0]) if len(r) else None) or pd.Timestamp.now().normalize()


# ------------------------------------------------------------------------------------
def q_bomba_observado(pr: pd.Series, perfil: PerfilPVT, par: ParametrosPozo, bo: Optional[float] = None) -> Optional[float]:
    """Caudal a condiciones de bomba de una prueba: qo·Bo + qw + qdil(si fondo). None si faltan datos."""
    qo = pr.get("qo_bnpd")
    if qo is None or pd.isna(qo) or qo <= 0:
        return None
    qw = pr.get("qw_bapd")
    if qw is None or pd.isna(qw):
        bsw = pr.get("bsw_pct")
        qw = qo * (bsw / 100) / (1 - bsw / 100) if bsw is not None and not pd.isna(bsw) and bsw < 100 else 0.0
    qd = pr.get("qdil_bdnpd")
    qd = 0.0 if qd is None or pd.isna(qd) or par.inyeccion != "FONDO" else float(qd)
    if bo is None:
        pip = pr.get("pip_psi")
        bo = float(perfil.bo(float(pip) if pip is not None and not pd.isna(pip) else 0.6 * par.p_est, par.tyac))
    return float(qo) * bo + float(qw) + qd


def puntos_ruta_a(db: BaseDatos, par: ParametrosPozo, perfil: PerfilPVT) -> pd.DataFrame:
    """Pruebas físicas válidas para la bomba ACTUAL (posteriores a su activación y con el mismo desplazamiento)."""
    pr = db.leer_tabla("pruebas_pozo", "id_pozo=?", (par.id_pozo,), orden="fecha")
    if pr.empty:
        return pr
    f_act = _fecha(par.fecha_activacion)
    filas = []
    for _, r in pr.iterrows():
        f = _fecha(r["fecha"])
        if r.get("es_estimada") == 1 or f is None or f_act is None or f < f_act:
            continue
        cap = r.get("bomba_cap_bpd_rpm")
        if cap is None or pd.isna(cap) or abs(float(cap) - par.cap_bpd_rpm) > 0.01:
            continue
        if not r.get("rpm") or pd.isna(r["rpm"]) or r["rpm"] <= 0:
            continue
        q = q_bomba_observado(r, perfil, par)
        if q is None:
            continue
        filas.append(dict(fecha=f, t_dias=(f - f_act).days, fuente=r["fuente"], rpm=float(r["rpm"]), q_obs=q,
                          fc_i=q / (par.cap_bpd_rpm * float(r["rpm"])), qo=r["qo_bnpd"], pip_psi=r.get("pip_psi"),
                          p_cabezal=r.get("p_cabezal_psi")))
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------------
def _eap_modelo(fc_i_modelo: np.ndarray, fc_i_obs: np.ndarray) -> float:
    """EAP (%) sobre el caudal: (q_modelo − q_obs)/q_obs ≡ (Fc_modelo − Fc_obs)/Fc_obs a igual cap·RPM."""
    return float(np.mean(np.abs(fc_i_modelo - fc_i_obs) / fc_i_obs) * 100)


def ajustar_modelos(df: pd.DataFrame, t_hoy_dias: float, objetivo_pct: float = 5.0,
                    horizonte_extrapolacion_dias: float = 90.0) -> Dict[str, Any]:
    """
    Ajusta Fc con regresión no lineal sobre el error relativo (scipy.optimize.least_squares):
        ULTIMA_PRUEBA : Fc = Fc de la prueba más reciente
        CONSTANTE     : Fc = Fc0                                   (≥2 pruebas)
        DESGASTE_EXP  : Fc(t) = Fc0·exp(−k·t),  k ≥ 0, t en días   (≥3 pruebas en fechas distintas)
    CRITERIO (documento de diseño): el modelo debe reproducir la ÚLTIMA prueba con EAP < objetivo (5 %). Entre los que
    lo cumplen se elige el de menor EAP sobre toda la serie; el exponencial solo se prefiere al constante si baja el EAP
    de la serie al menos 20 % (parsimonia). Si ninguno cumple, se usa ULTIMA_PRUEBA y se avisa.
    EXTRAPOLACIÓN: el Fc de hoy no se proyecta más de `horizonte_extrapolacion_dias` después de la última prueba.
    """
    d = df.sort_values("t_dias")
    y, t = d["fc_i"].to_numpy(float), d["t_dias"].to_numpy(float)
    t_ult = float(t[-1])
    t_eval = min(t_hoy_dias, t_ult + horizonte_extrapolacion_dias)
    cand: Dict[str, Dict[str, Any]] = {}

    def registrar(nombre, params, f_modelo):
        fi = f_modelo(t)
        cand[nombre] = dict(params=params, eap=_eap_modelo(fi, y), eap_ultima=float(abs(fi[-1] - y[-1]) / y[-1] * 100),
                            fc_hoy=float(max(f_modelo(np.array([t_eval]))[0], 0.05)),
                            extrapolado=bool(t_hoy_dias > t_eval))

    registrar("ULTIMA_PRUEBA", {"fc0": float(y[-1])}, lambda tt: np.full_like(tt, y[-1], dtype=float))
    if len(y) >= 2:
        r = least_squares(lambda p: (p[0] - y) / y, x0=[float(np.median(y))], bounds=([0.02], [1.3]))
        fc0 = float(r.x[0])
        registrar("CONSTANTE", {"fc0": fc0}, lambda tt: np.full_like(tt, fc0, dtype=float))
    if len(y) >= 3 and np.ptp(t) >= 30:
        r = least_squares(lambda p: (p[0] * np.exp(-p[1] * t) - y) / y, x0=[float(y[0]), 1e-3],
                          bounds=([0.02, 0.0], [1.3, 0.05]))
        fc0, k = float(r.x[0]), float(r.x[1])
        registrar("DESGASTE_EXP", {"fc0": fc0, "k_por_dia": k}, lambda tt: fc0 * np.exp(-k * tt))
    pool = {k: v for k, v in cand.items() if v["eap_ultima"] < objetivo_pct}
    if not pool:
        pool = {"ULTIMA_PRUEBA": cand["ULTIMA_PRUEBA"]}
    elegido = min(pool, key=lambda k: pool[k]["eap"])
    if elegido == "DESGASTE_EXP" and "CONSTANTE" in pool and pool["DESGASTE_EXP"]["eap"] >= 0.8 * pool["CONSTANTE"]["eap"]:
        elegido = "CONSTANTE"
    return dict(modelo=elegido, candidatos=cand, **cand[elegido])


def fc_ruta_b(db: BaseDatos, par: ParametrosPozo, perfil: PerfilPVT) -> Tuple[float, str, str, Dict[str, float]]:
    """
    Bomba sin prueba física posterior. Devuelve (Fc, ruta, modelo, detalle).
    PBA ACTUAL BNPD (REPORTE) = petróleo de tanque a las RPM actuales; se convierte a caudal de bomba:
        Fc = [PBA·(Bo + WOR) + qdil(fondo)] / (cap·RPM)
    Si no es plausible (0.3-1.0) o no hay datos, se usa Fc de bomba nueva (config, 0.875).
    """
    fc_def = float(db.get_config("fc_bomba_nueva"))
    rep = db.leer_tabla("reporte_estado", "id_pozo=?", (par.id_pozo,), orden="fecha_reporte DESC")
    det: Dict[str, float] = {"fc_bomba_nueva": fc_def}
    if len(rep):
        r = rep.iloc[0]
        pba, rpm, efic = r.get("pba_actual_bnpd"), par.rpm_actual, r.get("efic_frac")
        if pba is not None and not pd.isna(pba) and pba > 0 and rpm:
            wor = par.bsw / (1 - par.bsw)
            bo = float(perfil.bo(0.6 * par.p_est, par.tyac))
            qd = par.qdil if par.inyeccion == "FONDO" else 0.0
            fc_pba = (float(pba) * (bo + wor) + qd) / (par.cap_bpd_rpm * rpm)
            det.update(pba_actual_bnpd=float(pba), rpm_actual=float(rpm), efic_reporte=float(efic) if efic is not None and not pd.isna(efic) else np.nan,
                       fc_derivado_pba=float(fc_pba))
            if 0.3 <= fc_pba <= 1.0:
                return float(fc_pba), "RUTA_B_REPORTE", "REPORTE", det
    return fc_def, "RUTA_B_BOMBA_NUEVA", "DEFECTO", det


# ------------------------------------------------------------------------------------
class CalibradorFc:
    """Calibración de Fc (y de la IPR) por pozo, con registro en la bitácora y en `calibracion_fc`."""

    def __init__(self, db: BaseDatos, bitacora: Optional[Bitacora] = None):
        self.db, self.bit = db, bitacora or obtener_bitacora()
        self.motor = MotorNodal(db, self.bit)

    # ------------------------------------------------------------------ Fc
    def calibrar(self, id_pozo: str, guardar: bool = True, calibrar_ipr: bool = True) -> ResultadoFc:
        perfil = self.motor.pvt.resolver(id_pozo)
        par = cargar_parametros(self.db, id_pozo, perfil)
        meta = dict(bomba=f"{par.marca or '?'} {par.modelo or '?'} (cap {par.cap_bpd_rpm:g} bpd/rpm)",
                    fecha_activacion=par.fecha_activacion)
        objetivo = float(self.db.get_config("eap_objetivo_fc_pct"))
        df = puntos_ruta_a(self.db, par, perfil)
        hoy = _hoy(self.db, id_pozo)
        f_act = _fecha(par.fecha_activacion)
        msgs: List[str] = []
        if len(df):
            t_hoy = float((hoy - f_act).days) if f_act is not None else float(df["t_dias"].max())
            aj = ajustar_modelos(df, t_hoy, objetivo)
            cumple = aj["eap_ultima"] < objetivo
            res = ResultadoFc(id_pozo, float(np.clip(aj["fc_hoy"], 0.05, 1.3)), "RUTA_A_PRUEBA_FISICA", aj["modelo"], aj["eap_ultima"],
                              len(df), bool(cumple), "", parametros=aj["params"], detalle=df, **meta)
            msgs.append(f"Ruta A: {len(df)} prueba(s) física(s) posteriores a la activación de la bomba actual "
                        f"({par.fecha_activacion}); modelo {aj['modelo']}, Fc = {res.fc:.3f}, EAP vs última prueba = {aj['eap_ultima']:.1f} % "
                        f"(serie completa {aj['eap']:.1f} %; {'cumple' if cumple else 'NO cumple'} el objetivo de {objetivo:g} %).")
            dias_sin_prueba = (hoy - df["fecha"].max()).days
            if dias_sin_prueba > 90:
                msgs.append(f"La última prueba física tiene {dias_sin_prueba} días: el desgaste posterior no está medido"
                            + ("; Fc proyectado solo 90 días" if aj.get("extrapolado") and aj["modelo"] == "DESGASTE_EXP" else "") + ". Programe una prueba de tanque.")
            if len(df) < 3:
                msgs.append("Pocas pruebas (<3): el modelo de desgaste no es identificable; se usa el valor observado/constante.")
            nivel = "decision" if cumple else "aviso"
        else:
            fc, ruta, modelo, det = fc_ruta_b(self.db, par, perfil)
            res = ResultadoFc(id_pozo, fc, ruta, modelo, None, 0, None, ETIQUETA_BOMBA_NUEVA, parametros=det, **meta)
            origen = (f"Fc derivado de PBA ACTUAL BNPD del REPORTE ({det.get('pba_actual_bnpd', float('nan')):g} BNPD a "
                      f"{det.get('rpm_actual', float('nan')):g} RPM)" if ruta == "RUTA_B_REPORTE"
                      else f"Fc inicial de bomba nueva ({fc:g})")
            msgs.append(f"Ruta B: sin prueba física posterior a la activación ({par.fecha_activacion}) de la bomba actual; "
                        f"{origen}. {ETIQUETA_BOMBA_NUEVA}.")
            nivel = "aviso"
            n_old = len(self.db.leer_tabla("pruebas_pozo", "id_pozo=?", (id_pozo,)))
            if n_old:
                msgs.append(f"Se descartaron las {n_old} pruebas históricas del pozo por corresponder a otra bomba "
                            "(cruce temporal).")
        getattr(self.bit, nivel)(MOD, " ".join(msgs), id_pozo)
        res.mensajes = msgs
        if calibrar_ipr:
            self._calibrar_ipr(res, perfil, par)
        if guardar:
            self._guardar(res)
        return res

    # --------------------------------------------------- daño / IPR con PIP medida
    def _calibrar_ipr(self, res: ResultadoFc, perfil: PerfilPVT, par: ParametrosPozo) -> None:
        """
        Con la última prueba física que trae PIP medida: Pwf = PIP + g·ΔTVD y se ajusta J (skin en Joshi, multiplicador en IP
        del Cierre) para que IPR(Pwf) = qo medido. Sin PIP medida la IPR queda sin calibrar (se avisa).
        """
        df = res.detalle
        if df is None or df.empty or "pip_psi" not in df or df["pip_psi"].dropna().empty:
            if res.ruta == "RUTA_A_PRUEBA_FISICA":
                self.bit.info(MOD, "IPR sin calibrar: las pruebas físicas no traen PIP medida.", par.id_pozo)
            return
        u = df.dropna(subset=["pip_psi"]).sort_values("fecha").iloc[-1]
        ipr0 = construir_ipr(self.db, perfil, par)
        rho = (1 - par.bsw) * float(perfil.rho_oil(max(float(u["pip_psi"]), 1.0), par.tyac)) + par.bsw * par.sgw
        pwf = float(u["pip_psi"]) + rho * PSI_FT_POR_GCC * (par.tvd_arena - par.tvd_bomba)
        shape = float(ipr0.q(pwf)) / ipr0.j if ipr0.j > 0 else 0.0
        if pwf >= ipr0.pr or shape <= 0:
            self.bit.aviso(MOD, f"IPR no calibrable: Pwf estimada ({pwf:.0f}) ≥ presión estática ({ipr0.pr:.0f}).", par.id_pozo)
            return
        j_eff = float(u["qo"]) / shape
        if ipr0.fuente == "JOSHI" and ipr0.bhl > 0:
            res.skin = float((ipr0.c_num / j_eff - ipr0.f0) / ipr0.bhl)
            ctx = f"skin = {res.skin:.1f}"
        else:
            res.mult_ip = float(j_eff / ipr0.j)
            ctx = f"multiplicador de IP = {res.mult_ip:.2f}"
        res.ipr_calibrada = True
        self.bit.decision(MOD, f"IPR calibrada con la prueba del {u['fecha'].date()} (qo {float(u['qo']):g} BNPD, PIP medida "
                          f"{float(u['pip_psi']):g} psi → Pwf {pwf:.0f} psi): J efectivo {j_eff:.3f} bpd/psi, {ctx}. "
                          "La presión estática usada es la actual (puede haber declinado desde la prueba).", par.id_pozo)

    # ---------------------------------------------------------------- guardar
    def _guardar(self, res: ResultadoFc) -> None:
        det = {"parametros": res.parametros, "mensajes": res.mensajes, "ipr_calibrada": res.ipr_calibrada}
        self.db.ejecutar(
            "INSERT INTO calibracion_fc(id_pozo, fecha, tipo, fc, skin, eap_pct, n_datos, bomba_modelo, estado, detalle_json, creado)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (res.id_pozo, datetime.now().strftime("%Y-%m-%d"), res.ruta, res.fc, res.skin,
             None if res.eap_pct is None else float(res.eap_pct), res.n_datos, res.bomba,
             res.etiqueta_ui or ("OK" if res.cumple_eap else "EAP_ALTO"), json.dumps(det, default=float, ensure_ascii=False),
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

    def ultima(self, id_pozo: str) -> Optional[Dict[str, Any]]:
        d = self.db.leer_tabla("calibracion_fc", "id_pozo=?", (id_pozo,), orden="id DESC")
        return None if d.empty else d.iloc[0].to_dict()

    # ---------------------------------------------------------- pozo listo
    def pozo_calibrado(self, id_pozo: str) -> Tuple[PozoNodal, ResultadoFc]:
        """Calibra Fc/IPR y devuelve el `PozoNodal` listo para simular y optimizar."""
        res = self.calibrar(id_pozo)
        return self.motor.preparar(id_pozo, fc=res.fc, skin=res.skin, mult=res.mult_ip), res

    # ----------------------------------------------- diagnóstico histórico Fc(t)
    def serie_historica(self, id_pozo: str) -> pd.DataFrame:
        """
        Fc de cada prueba FÍSICA del historial con la bomba que estaba instalada ese día (columna `bomba_cap_bpd_rpm` ya asignada
        por la ingesta). Pruebas SIN_REGISTRO (sin bomba conocida) se omiten. Sirve para graficar el desgaste del elastómero.
        """
        perfil = self.motor.pvt.resolver(id_pozo)
        par = cargar_parametros(self.db, id_pozo, perfil)
        pr = self.db.leer_tabla("pruebas_pozo", "id_pozo=? AND es_estimada=0", (id_pozo,), orden="fecha")
        filas = []
        for _, r in pr.iterrows():
            cap = r.get("bomba_cap_bpd_rpm")
            if cap is None or pd.isna(cap) or not r.get("rpm") or pd.isna(r["rpm"]):
                continue
            q = q_bomba_observado(r, perfil, par)
            if q is None:
                continue
            filas.append(dict(fecha=_fecha(r["fecha"]), fuente=r["fuente"], bomba_estado=r["bomba_estado"], cap=float(cap),
                              rpm=float(r["rpm"]), qo_bnpd=r["qo_bnpd"], q_bomba=q, fc=q / (float(cap) * float(r["rpm"]))))
        return pd.DataFrame(filas)

    # ----------------------------------------- validación cruzada con sensor
    def validar_contra_sensor(self, id_pozo: str) -> Dict[str, Any]:
        """
        Compara PIP y Pdescarga calculadas contra el Historial de sensor de fondo. Cruce temporal: solo se usan registros cuya bomba
        es conocida; las filas anteriores a la bomba ACTUAL usan la bomba anterior INFERIDA (activación desconocida → confianza BAJA)
        y el Fc medio de las pruebas físicas de esa bomba. Devuelve EAP % de PIP y de Pd.
        """
        s = self.db.leer_tabla("sensor_fondo", "id_pozo=?", (id_pozo,), orden="fecha")
        if s.empty:
            return dict(disponible=False, motivo="El pozo no tiene registros de sensor de fondo.")
        perfil = self.motor.pvt.resolver(id_pozo)
        par = cargar_parametros(self.db, id_pozo, perfil)
        bombas = self.db.leer_tabla("bombas_instaladas", "id_pozo=?", (id_pozo,))
        hist = self.serie_historica(id_pozo)
        filas = []
        for _, r in s.dropna(subset=["rpm"]).iterrows():
            f = _fecha(r["fecha"])
            b = self._bomba_en_fecha(bombas, f)
            if b is None:
                continue
            cap, estado = b
            fcs = hist[(hist["cap"] - cap).abs() < 0.01]["fc"]
            if fcs.empty:
                continue
            par_i = ParametrosPozo(**{**par.__dict__, "cap_bpd_rpm": cap, "vrev_cc": cap * 110.4})
            pozo = PozoNodal(self.db, par_i, perfil, float(fcs.median()), bitacora=self.bit)
            sim = pozo.simular(float(r["rpm"]))
            filas.append(dict(fecha=f, rpm=r["rpm"], bomba_cap=cap, bomba_estado=estado,
                              confianza="ALTA" if estado == "ACTUAL" else "BAJA (bomba anterior inferida)",
                              pip_med=r["pip_psi"], pip_calc=sim["pip_psi"], pd_med=r["pd_psi"], pd_calc=sim["p_descarga_psi"]))
        d = pd.DataFrame(filas)
        if d.empty:
            return dict(disponible=False, motivo="Ningún registro de sensor coincide con una bomba conocida (cruce temporal).")
        eap_pip = float(np.nanmean(np.abs(d["pip_calc"] - d["pip_med"]) / d["pip_med"]) * 100)
        eap_pd = float(np.nanmean(np.abs(d["pd_calc"] - d["pd_med"]) / d["pd_med"]) * 100)
        self.bit.info(MOD, f"Validación con sensor ({len(d)} registros): EAP PIP = {eap_pip:.1f} %, EAP Pdescarga = {eap_pd:.1f} %. "
                      "Pwh y presión estática son las actuales; resultado indicativo.", id_pozo)
        return dict(disponible=True, n=len(d), eap_pip_pct=eap_pip, eap_pd_pct=eap_pd, detalle=d)

    @staticmethod
    def _bomba_en_fecha(bombas: pd.DataFrame, f: Optional[pd.Timestamp]) -> Optional[Tuple[float, str]]:
        if f is None or bombas.empty:
            return None
        for _, b in bombas.iterrows():
            a, r = _fecha(b["fecha_activacion"]), _fecha(b["fecha_retiro"])
            if b["estado"] == "ACTUAL" and a is not None and f >= a:
                return float(b["cap_bcp_bpd_rpm"]), "ACTUAL"
            if b["estado"] == "ANTERIOR_INFERIDA" and r is not None and f < r:
                return float(b["cap_bcp_bpd_rpm"]), "ANTERIOR_INFERIDA"
        return None


if __name__ == "__main__":
    import sys
    bd = BaseDatos(sys.argv[1] if len(sys.argv) > 1 else None)
    cal = CalibradorFc(bd)
    for pz in bd.listar_pozos()["id_pozo"]:
        try:
            r = cal.calibrar(pz, guardar=False)
            print(f"{pz}: Fc={r.fc:.3f} [{r.ruta}/{r.modelo}] n={r.n_datos} EAP={r.eap_pct} skin={r.skin:.1f} mult={r.mult_ip:.2f} {r.etiqueta_ui}")
        except DatosInsuficientes as e:
            print(pz, "→", e)
