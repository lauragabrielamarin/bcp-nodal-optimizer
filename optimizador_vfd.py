# -*- coding: utf-8 -*-
"""
optimizador_vfd.py
==================
Módulo 5 - Optimización autónoma de RPM del variador (VFD): maximiza el caudal de petróleo Qo cumpliendo 4 candados.

    1. PIP ≥ `pip_min_psi` (por defecto 0 = sin mínimo operativo; el 400 psi venía de una tesis y se retiró)
    2. Torque superficial ≤ torque máximo         de la sarta de cabillas (y de la bomba, si está cargado)
    3. ΔP bomba ≤ ΔP máximo del estator          según catálogo
    4. Frecuencia del VFD en [15, 60] Hz         (RPM = Hz · rpm_por_hz, acotada por rpm_min/rpm_max de la bomba)

MÉTODO
    Qo crece con las RPM mientras PIP baja y torque/ΔP suben, así que cada candado define un tope de RPM. Se barre la malla de
    RPM, se localiza la frontera factible con brentq y se maximiza Qo con scipy.optimize.minimize_scalar dentro del intervalo
    factible (verificado contra la malla). El candado que fija el tope queda indicado como `limitante`.

ESCENARIOS: además del resultado con los 4 candados se informa la operación que daría la Pwf óptima de la empresa (REPORTE)
    y un barrido de PIP mínima (400, 300, 200, 100 y 0 psi) para ver cuánto Qo se gana al relajar ese mínimo.
    Un candado sin dato (p. ej. ΔP máx. del estator o torque de cabilla no cargados) se marca NO EVALUADO y el resultado se
    declara INCOMPLETO: no es una recomendación segura de aplicar.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from auditoria_log import Bitacora, obtener_bitacora
from base_datos import BaseDatos
from calibracion_fc import CalibradorFc, ResultadoFc
from motor_nodal import PozoNodal
from motor_pvt import DatosInsuficientes

MOD = "optimizador_vfd"
NOMBRES_CANDADO = {"PIP": "PIP ≥ mínima", "TORQUE": "Torque ≤ máx. cabillas", "DELTA_P": "ΔP bomba ≤ ΔP máx. estator",
                   "FRECUENCIA": "Frecuencia VFD en rango"}


@dataclass
class Candado:
    clave: str
    nombre: str
    evaluado: bool
    ok: Optional[bool]
    valor: Optional[float]
    limite: Optional[float]
    unidad: str
    nota: str = ""

    @property
    def semaforo(self) -> str:
        """'verde' cumple, 'rojo' viola, 'gris' no evaluable (falta dato)."""
        return "gris" if not self.evaluado else ("verde" if self.ok else "rojo")


@dataclass
class ResultadoOptimizacion:
    id_pozo: str
    estado: str             # OPTIMO | SIN_SOLUCION_SEGURA | DATOS_INSUFICIENTES
    completo: bool          # False si algún candado no se pudo evaluar
    mensajes: List[str] = field(default_factory=list)
    rpm_actual: Optional[float] = None
    rpm_optima: Optional[float] = None
    hz_optima: Optional[float] = None
    qo_actual: Optional[float] = None
    qo_optimo: Optional[float] = None
    delta_qo: Optional[float] = None
    pip_actual: Optional[float] = None
    pip_optima: Optional[float] = None
    pwf_actual: Optional[float] = None
    pwf_optima: Optional[float] = None
    torque_optimo: Optional[float] = None
    dp_optimo: Optional[float] = None
    limitante: Optional[str] = None
    pip_min_usada: Optional[float] = None
    fc: Optional[float] = None
    ruta_fc: Optional[str] = None
    etiqueta_ui: str = ""
    candados_actual: List[Candado] = field(default_factory=list)
    candados_optimo: List[Candado] = field(default_factory=list)
    referencia_pwf_empresa: Optional[Dict[str, Any]] = None
    curva: pd.DataFrame = field(default_factory=pd.DataFrame)
    advertencias: List[str] = field(default_factory=list)


class OptimizadorVFD:
    def __init__(self, db: BaseDatos, bitacora: Optional[Bitacora] = None):
        self.db, self.bit = db, bitacora or obtener_bitacora()
        self.cal = CalibradorFc(db, self.bit)
        self.ov: Dict[str, float] = {}        # sustituciones temporales de parámetros (análisis de sensibilidad)

    def _p(self, clave: str) -> float:
        """Parámetro de configuración, o su sustitución temporal si se está haciendo una sensibilidad."""
        return float(self.ov[clave]) if clave in self.ov else float(self.db.get_config(clave))

    # ------------------------------------------------------------ candados
    def evaluar_candados(self, pozo: PozoNodal, s: Dict[str, Any], pip_min: float) -> List[Candado]:
        par = pozo.par
        tq_lim = [x for x in (par.torque_max_cabilla, par.torque_max_bomba) if x]
        lo, hi = self.limites_rpm(pozo)
        out = [Candado("PIP", NOMBRES_CANDADO["PIP"], True, (s["pip_psi"] >= pip_min - 0.5) and not s["agota_yacimiento"], s["pip_psi"],
                       pip_min, "psi", "yacimiento agotado: la bomba pide más de lo que aporta la IPR (Pwf = 0)" if s["agota_yacimiento"] else "")]
        if tq_lim:
            out.append(Candado("TORQUE", NOMBRES_CANDADO["TORQUE"], True, s["torque_ftlb"] <= min(tq_lim) + 0.5, s["torque_ftlb"],
                               min(tq_lim), "ft·lb", "" if par.torque_max_cabilla else "solo torque máx. de la bomba (falta el de cabilla)"))
        else:
            out.append(Candado("TORQUE", NOMBRES_CANDADO["TORQUE"], False, None, s["torque_ftlb"], None, "ft·lb",
                               "falta torque máximo de cabilla/bomba"))
        if par.dp_max_bomba:
            out.append(Candado("DELTA_P", NOMBRES_CANDADO["DELTA_P"], True, s["dp_bomba_psi"] <= par.dp_max_bomba + 0.5,
                               s["dp_bomba_psi"], par.dp_max_bomba, "psi"))
        else:
            out.append(Candado("DELTA_P", NOMBRES_CANDADO["DELTA_P"], False, None, s["dp_bomba_psi"], None, "psi",
                               "falta ΔP máximo del estator (catálogo de bombas)"))
        hz_lo, hz_hi = self._p("freq_min_hz"), self._p("freq_max_hz")
        out.append(Candado("FRECUENCIA", NOMBRES_CANDADO["FRECUENCIA"], True, hz_lo - 1e-6 <= s["hz"] <= hz_hi + 1e-6, s["hz"],
                           hz_hi, "Hz", f"rango {hz_lo:g}-{hz_hi:g} Hz ≈ {lo:.0f}-{hi:.0f} RPM"))
        return out

    def limites_rpm(self, pozo: PozoNodal):
        par = pozo.par
        k = self._p("rpm_por_hz")
        lo = max(self._p("freq_min_hz") * k, par.rpm_min)
        hi = min(self._p("freq_max_hz") * k, par.rpm_max)
        return lo, hi

    def _holgura(self, pozo: PozoNodal, s: Dict[str, Any], pip_min: float) -> Dict[str, float]:
        """Holgura normalizada (≥0 = cumple) de cada candado evaluable."""
        par = pozo.par
        # Si la bomba pide más de lo que la IPR puede dar (Pwf = 0) el punto NO es factible aunque PIP ≥ mínima.
        h = {"PIP": -1.0 if s["agota_yacimiento"] else (s["pip_psi"] - pip_min) / max(pip_min, 100.0)}
        tq = [x for x in (par.torque_max_cabilla, par.torque_max_bomba) if x]
        if tq:
            h["TORQUE"] = (min(tq) - s["torque_ftlb"]) / min(tq)
        if par.dp_max_bomba:
            h["DELTA_P"] = (par.dp_max_bomba - s["dp_bomba_psi"]) / par.dp_max_bomba
        return h

    # ------------------------------------------------------------ búsqueda
    def buscar(self, pozo: PozoNodal, pip_min: float) -> Dict[str, Any]:
        """Máximo Qo factible. Devuelve rpm, simulación, limitante y la malla evaluada."""
        lo, hi = self.limites_rpm(pozo)
        grid = np.linspace(lo, hi, 36)
        sims = [pozo.simular(float(n)) for n in grid]
        hol = [self._holgura(pozo, s, pip_min) for s in sims]
        factible = [min(h.values()) >= 0 for h in hol]
        curva = pd.DataFrame(sims)
        if not factible[0]:
            lim = min(hol[0], key=hol[0].get)
            return dict(rpm=None, sim=None, limitante=lim, curva=curva, lo=lo, hi=hi)
        i = len(grid) - 1 if all(factible) else int(np.argmin(factible)) - 1   # último punto factible contiguo
        n_max = float(grid[i])
        limitante = "FRECUENCIA" if all(factible) else None
        if not all(factible):
            def g(n):
                return min(self._holgura(pozo, pozo.simular(float(n)), pip_min).values())
            n_max = float(brentq(g, float(grid[i]), float(grid[i + 1]), xtol=0.01)) - 0.02   # lado seguro
            h_fin = self._holgura(pozo, pozo.simular(n_max), pip_min)
            limitante = min(h_fin, key=h_fin.get)       # candado más ajustado en la frontera
        r = minimize_scalar(lambda n: -pozo.simular(float(n))["qo_bnpd"], bounds=(lo, n_max), method="bounded",
                            options={"xatol": 0.01})
        n_opt = float(r.x) if -r.fun >= pozo.simular(n_max)["qo_bnpd"] - 1e-6 else n_max
        n_opt = min(n_opt, n_max)
        return dict(rpm=n_opt, sim=pozo.simular(n_opt), limitante=limitante, curva=curva, lo=lo, hi=hi)

    def _referencia_pwf(self, pozo: PozoNodal, pip_min: float) -> Optional[Dict[str, Any]]:
        """Operación que produciría la Pwf óptima de la empresa (REPORTE), indicando qué candados viola."""
        objetivo = pozo.par.pwf_optima_empresa
        if not objetivo:
            return None
        lo, hi = self.limites_rpm(pozo)
        def f(n):
            return pozo.simular(float(n))["pwf_psi"] - objetivo
        try:
            if f(lo) < 0:
                return dict(pwf_objetivo=objetivo, alcanzable=False, nota="con RPM mínimas la Pwf ya es menor al objetivo")
            n = hi if f(hi) > 0 else brentq(f, lo, hi, xtol=0.01)
        except ValueError:
            return None
        s = pozo.simular(float(n))
        cand = self.evaluar_candados(pozo, s, pip_min)
        return dict(pwf_objetivo=objetivo, alcanzable=bool(f(hi) <= 0), rpm=float(n), qo=s["qo_bnpd"], pip=s["pip_psi"],
                    torque=s["torque_ftlb"], dp=s["dp_bomba_psi"], candados_violados=[c.clave for c in cand if c.evaluado and not c.ok])

    def _validar_pip_reporte(self, id_pozo: str, pip_modelo: float) -> Optional[str]:
        """Compara la PIP modelada a las RPM actuales con la PIP del REPORTE (sensor o nivel). Avisa si difiere >25 %."""
        rep = self.db.leer_tabla("reporte_estado", "id_pozo=?", (id_pozo,), orden="fecha_reporte DESC")
        if rep.empty:
            return None
        for col, nombre in (("pip_sensor_psi", "sensor"), ("pip_nivel_psi", "registro de nivel")):
            try:
                v = float(rep[col].iloc[0])
            except (TypeError, ValueError):
                continue
            if np.isnan(v) or v <= 0:
                continue
            err = abs(pip_modelo - v) / v * 100
            msg = (f"Validación: PIP modelada {pip_modelo:.0f} psi vs {v:.0f} psi del REPORTE ({nombre}): error {err:.0f} %.")
            if err > 25:
                msg += (" Discrepancia grande: revise IP/presión estática, Fc, diámetro de tubing/cabilla o la lectura de nivel; "
                        "el óptimo no es confiable hasta cuadrar la PIP.")
                self.bit.aviso(MOD, msg, id_pozo)
            else:
                self.bit.info(MOD, msg, id_pozo)
            return msg
        return None

    # -------------------------------------------------------------- principal
    def optimizar(self, id_pozo: str, pip_min: Optional[float] = None, guardar: bool = True,
                  pozo: Optional[PozoNodal] = None, fcr: Optional[ResultadoFc] = None) -> ResultadoOptimizacion:
        """`pozo` y `fcr` (de `CalibradorFc.pozo_calibrado`) se pueden pasar para no recalcular PVT/Fc."""
        pip_min = float(self.db.get_config("pip_min_psi") if pip_min is None else pip_min)
        try:
            if pozo is None or fcr is None:
                pozo, fcr = self.cal.pozo_calibrado(id_pozo)
        except DatosInsuficientes as e:
            self.bit.alerta(MOD, f"Optimización imposible: {e}", id_pozo)
            return ResultadoOptimizacion(id_pozo, "DATOS_INSUFICIENTES", False, [str(e)])
        par = pozo.par
        res = ResultadoOptimizacion(id_pozo, "OPTIMO", True, fc=fcr.fc, ruta_fc=fcr.ruta, etiqueta_ui=fcr.etiqueta_ui,
                                    pip_min_usada=pip_min, advertencias=list(par.avisos) + list(fcr.mensajes))
        # operación actual
        if par.rpm_actual:
            sa = pozo.simular(par.rpm_actual)
            res.rpm_actual, res.qo_actual, res.pip_actual, res.pwf_actual = par.rpm_actual, sa["qo_bnpd"], sa["pip_psi"], sa["pwf_psi"]
            res.candados_actual = self.evaluar_candados(pozo, sa, pip_min)
            res.completo = all(c.evaluado for c in res.candados_actual)
            v = self._validar_pip_reporte(par.id_pozo, sa["pip_psi"])
            if v:
                res.advertencias.append(v)
        # óptimo
        b = self.buscar(pozo, pip_min)
        res.curva = b["curva"]
        res.referencia_pwf_empresa = self._referencia_pwf(pozo, pip_min)
        if b["rpm"] is None:
            res.estado = "SIN_SOLUCION_SEGURA"
            res.limitante = b["limitante"]
            res.mensajes.append(
                f"Ninguna RPM entre {b['lo']:.0f} y {b['hi']:.0f} cumple los candados; el que falla incluso con RPM mínimas es "
                f"«{NOMBRES_CANDADO[b['limitante']]}». Con presión estática {par.p_est:g} psi y PIP mínima {pip_min:g} psi el drawdown "
                "disponible es casi nulo: revise el candado de PIP (barrido de sensibilidad) o la presión estática.")
            self.bit.alerta(MOD, res.mensajes[-1], id_pozo)
        else:
            s = b["sim"]
            res.rpm_optima, res.hz_optima, res.qo_optimo = round(b["rpm"], 1), s["hz"], s["qo_bnpd"]
            res.pip_optima, res.pwf_optima, res.torque_optimo, res.dp_optimo = s["pip_psi"], s["pwf_psi"], s["torque_ftlb"], s["dp_bomba_psi"]
            res.limitante = b["limitante"]
            res.candados_optimo = self.evaluar_candados(pozo, s, pip_min)
            if res.qo_actual is not None:
                res.delta_qo = res.qo_optimo - res.qo_actual
            res.completo = all(c.evaluado for c in res.candados_optimo)
            txt = (f"RPM óptima {res.rpm_optima:g} ({res.hz_optima:.1f} Hz), Qo {res.qo_optimo:.0f} BNPD"
                   + (f" ({res.delta_qo:+.0f} vs {res.qo_actual:.0f} modelado a {res.rpm_actual:g} RPM)" if res.delta_qo is not None else "")
                   + f"; PIP {res.pip_optima:.0f} psi, Pwf {res.pwf_optima:.0f} psi, torque {res.torque_optimo:.0f} ft·lb, "
                   f"ΔP bomba {res.dp_optimo:.0f} psi. Candado limitante: {NOMBRES_CANDADO.get(res.limitante, res.limitante)}.")
            if res.qo_actual is not None and res.qo_optimo < res.qo_actual - 1:
                res.mensajes.append("Operación ACTUAL viola candados: el óptimo seguro REDUCE el caudal respecto al actual.")
            if not res.completo:
                faltan = [c.nombre for c in res.candados_optimo if not c.evaluado]
                res.mensajes.append("RESULTADO INCOMPLETO — candados sin evaluar por falta de datos: " + "; ".join(faltan) +
                                    ". No aplicar en campo hasta cargarlos.")
            self.bit.decision(MOD, txt + (" [INCOMPLETO]" if not res.completo else ""), id_pozo)
        if res.etiqueta_ui:
            res.advertencias.insert(0, res.etiqueta_ui)
        if guardar and res.rpm_optima is not None:
            self._guardar(res)
        return res

    def _guardar(self, r: ResultadoOptimizacion) -> None:
        rest = {"limitante": r.limitante, "pip_min": r.pip_min_usada, "completo": r.completo, "fc": r.fc, "ruta_fc": r.ruta_fc,
                "candados": [dict(clave=c.clave, ok=c.ok, valor=c.valor, limite=c.limite, evaluado=c.evaluado) for c in r.candados_optimo]}
        self.db.ejecutar(
            "INSERT INTO optimizacion_rpm(id_pozo, fecha_calculo, rpm_actual, rpm_optima, qo_actual, qo_optimo, delta_qo, pip_psi, "
            "pwf_psi, torque_ftlb, delta_p_psi, restricciones_json, creado) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r.id_pozo, datetime.now().strftime("%Y-%m-%d"), r.rpm_actual, r.rpm_optima, r.qo_actual, r.qo_optimo, r.delta_qo,
             r.pip_optima, r.pwf_optima, r.torque_optimo, r.dp_optimo, json.dumps(rest, default=float, ensure_ascii=False),
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

    # ------------------------------------------------------- sensibilidad PIP
    def barrido_pip_min(self, id_pozo: str, valores=(400, 300, 200, 100, 0),
                        pozo: Optional[PozoNodal] = None) -> pd.DataFrame:
        """Qo óptimo para distintas PIP mínimas (cuánto Qo se gana al relajar el mínimo)."""
        if pozo is None:
            pozo, _ = self.cal.pozo_calibrado(id_pozo)
        filas = []
        for v in valores:
            b = self.buscar(pozo, float(v))
            s = b["sim"]
            filas.append(dict(pip_min_psi=v, rpm_optima=None if s is None else round(b["rpm"], 1),
                              qo_bnpd=None if s is None else s["qo_bnpd"], pip_psi=None if s is None else s["pip_psi"],
                              pwf_psi=None if s is None else s["pwf_psi"], limitante=b["limitante"]))
        return pd.DataFrame(filas)

    def optimizar_todos(self, pip_min: Optional[float] = None) -> pd.DataFrame:
        filas = []
        for pz in self.db.listar_pozos()["id_pozo"]:
            r = self.optimizar(pz, pip_min)
            filas.append(dict(id_pozo=pz, estado=r.estado, completo=r.completo, rpm_actual=r.rpm_actual, rpm_optima=r.rpm_optima,
                              qo_actual=r.qo_actual, qo_optimo=r.qo_optimo, delta_qo=r.delta_qo, pip=r.pip_optima, limitante=r.limitante,
                              fc=r.fc, ruta_fc=r.ruta_fc))
        return pd.DataFrame(filas)


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 230, "display.max_columns", 30)
    bd = BaseDatos(sys.argv[1] if len(sys.argv) > 1 else None)
    print(OptimizadorVFD(bd).optimizar_todos().round(2).to_string(index=False))
