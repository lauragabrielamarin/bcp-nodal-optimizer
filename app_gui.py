# -*- coding: utf-8 -*-
"""
app_gui.py
==========
Módulo 6 - Interfaz gráfica (CustomTkinter + Matplotlib) del Optimizador Nodal BCP - extra-heavy oil field

ESTRUCTURA DEL ARCHIVO
  1. Capa de servicios (sin ventanas, se puede probar sola):  `Servicios`, `Analisis`, `construir_comentarios`
  2. Trazabilidad de resultados (botón «?»):                  `construir_ayuda` y los constructores `_ay_*`
  3. Componentes gráficos reutilizables:                      `Tarjeta`, `TablaTree`, `Grafico`, `BotonAyuda`, `Formulario`
  4. Ventana principal con una pestaña por módulo:            `App`

PRINCIPIOS DE LA INTERFAZ
  * Cada campo de entrada muestra un EJEMPLO, su UNIDAD y, mientras se escribe, cómo se INTERPRETÓ el valor (para detectar
    errores de transcripción: «1.371» → 1371, «2,83» → 2.83).
  * Todo dato que falta o que el programa tuvo que asumir aparece como NOTA del analista en la pantalla (no solo en la bitácora).
  * Cada resultado tiene un botón «?» que explica qué es, de dónde sale, qué valores usó y cuáles eran DATOS, CONSTANTES del
    modelo, PARÁMETROS configurables, VALORES ASUMIDOS o CALCULADOS.
  * Los cálculos pesados corren en un hilo aparte para que la ventana no se congele.

Dependencias: customtkinter, matplotlib, pandas, numpy, scipy, openpyxl  (tkinter viene con Python).
"""
from __future__ import annotations

import queue
import sys
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from auditoria_log import Bitacora, EntradaBitacora, obtener_bitacora
from base_datos import (CONFIG_DEFECTO, ENTIDADES, BaseDatos, CampoSpec, parsear_numero)
from calibracion_fc import ETIQUETA_BOMBA_NUEVA, CalibradorFc
from ingesta_datos import IngestorExcel, exportar_plantilla_manual
from motor_nodal import (CONFIG_NODAL, K_HID, PSI_FT_POR_GCC, cfg, config_nodal)
from motor_pvt import DatosInsuficientes, MuestraLab, cotejar_muestra
from optimizador_vfd import NOMBRES_CANDADO, OptimizadorVFD
from analisis_extra import (COL as COL_NODAL, Hover, curvas_nodales, dibujar_nodal, dibujar_tornado, ranking_global, sensibilidad as _sensibilidad)

# ------------------------------------------------------------------ librerías gráficas (opcionales para poder probar la lógica)
try:
    import customtkinter as ctk
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure
    GUI_DISPONIBLE = True
except ImportError as _e:                      # pragma: no cover - solo cuando falta tkinter/customtkinter
    GUI_DISPONIBLE = False
    _ERROR_GUI = str(_e)

    class _Base:
        def __init__(self, *a, **k):
            pass

    class _CtkFalso:
        CTk = CTkFrame = CTkToplevel = CTkScrollableFrame = CTkButton = _Base
    ctk = _CtkFalso()                          # type: ignore

APP_TITULO = "Optimizador Nodal BCP — Extra-heavy oil field"
MOD = "app_gui"

# =====================================================================================
# 0. ESTILO Y UTILIDADES
# =====================================================================================
COLOR = dict(ok="#2e7d32", mal="#c62828", aviso="#ef6c00", info="#1565c0", gris="#757575", fondo="#f4f6f8",
             tarjeta="#ffffff", borde="#cfd8dc", texto="#263238", falta_bg="#ffebee", asumido_bg="#fff3e0",
             ok_bg="#e8f5e9", info_bg="#e3f2fd")

T_DATO, T_CONST, T_PARAM, T_ASUM, T_CALC = "DATO", "CONSTANTE", "PARÁMETRO", "ASUMIDO", "CALCULADO"
COLOR_TIPO = {T_DATO: "#1565c0", T_CONST: "#6a1b9a", T_PARAM: "#00838f", T_ASUM: "#ef6c00", T_CALC: "#2e7d32"}
LEYENDA_TIPOS = {
    T_DATO: "valor medido o escrito por usted (REPORTE, Cierre, pruebas, sensor, formularios, laboratorio).",
    T_CONST: "constante física o coeficiente de una correlación publicada, fijo dentro del código.",
    T_PARAM: "parámetro del modelo editable en la pestaña Configuración (tiene un valor por defecto).",
    T_ASUM: "no había dato: el programa usó un valor por defecto o una suposición. DEBE verificarse.",
    T_CALC: "resultado intermedio o final calculado por el programa a partir de los anteriores.",
}
ICONO_NOTA = {"FALTA": "✖", "SUPUESTO": "▲", "ALERTA": "⚠", "INFO": "ℹ"}
COLOR_NOTA = {"FALTA": COLOR["mal"], "SUPUESTO": COLOR["aviso"], "ALERTA": COLOR["mal"], "INFO": COLOR["info"]}
FONDO_NOTA = {"FALTA": COLOR["falta_bg"], "SUPUESTO": COLOR["asumido_bg"], "ALERTA": COLOR["falta_bg"], "INFO": COLOR["info_bg"]}


def fmt(v: Any, nd: int = 1, unidad: str = "") -> str:
    """Número con separador de miles y unidad; '—' si no hay valor."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—" if v in (None, "") else str(v)
    if not np.isfinite(x):
        return "—"
    s = f"{x:,.{nd}f}".replace(",", " ") if abs(x) >= 10000 else f"{x:.{nd}f}"
    return f"{s} {unidad}".strip()


# =====================================================================================
# 1. CAPA DE SERVICIOS (sin ventanas)
# =====================================================================================
@dataclass
class Comentario:
    """Nota para el analista que se muestra dentro de la aplicación."""
    nivel: str          # FALTA | SUPUESTO | ALERTA | INFO
    texto: str
    modulo: str = "GENERAL"   # PVT | IPR | VLP | BOMBA | FC | OPT | DATOS | GENERAL


@dataclass
class Analisis:
    """Resultado completo del análisis de un pozo (lo que consumen todas las pestañas)."""
    id_pozo: str
    estado: str = "OK"                      # OK | DATOS_INSUFICIENTES | ERROR
    error: Optional[str] = None
    perfil: Any = None                      # PerfilPVT
    pozo: Any = None                        # PozoNodal
    fc: Any = None                          # ResultadoFc
    opt: Any = None                         # ResultadoOptimizacion
    barrido: Optional[pd.DataFrame] = None
    hist_fc: Optional[pd.DataFrame] = None
    sensor: Optional[Dict[str, Any]] = None
    sim_actual: Optional[Dict[str, Any]] = None
    sim_opt: Optional[Dict[str, Any]] = None
    curva_ipr: Optional[pd.DataFrame] = None
    comentarios: List[Comentario] = field(default_factory=list)
    hora: str = ""
    pip_min: Optional[float] = None
    version: int = 0                        # versión de los datos con la que se calculó (Servicios.version_datos)

    def notas(self, *modulos: str) -> List[Comentario]:
        return [c for c in self.comentarios if c.modulo in modulos]


_PALABRAS_MODULO = [
    ("OPT", ("candado", "óptim", "optim", "incompleto", "sin solución")),
    ("BOMBA", ("torque", "estator", "catálogo", "bomba instalada", "desplazamiento", "rpm máx")),
    ("FC", ("fc ", "fc=", "prueba física", "ruta a", "ruta b", "bomba recién", "desgaste", "%efic")),
    ("IPR", ("joshi", "ipr", "permeab", "kh", "kv", "espesor", "longitud horizontal", "presión estática", "ip del cierre", "drenaje")),
    ("VLP", ("tubing", "cabilla", "md de la bomba", "tvd", "cabezal", "diluente", "inyección", "emulsi", "pwh")),
    ("PVT", ("pvt", "γg", "°api", "laboratorio", "muestra", "tyac", "correlaci", "bo ", "pb ", "viscos")),
]


def _modulo_de(texto: str) -> str:
    t = texto.lower()
    for mod, claves in _PALABRAS_MODULO:
        if any(k in t for k in claves):
            return mod
    return "GENERAL"


def _nivel_de(texto: str) -> str:
    t = texto.lower()
    if t.startswith("falta") or "no puede evaluarse" in t or "imposible" in t:
        return "FALTA"
    if any(k in t for k in ("difiere", "discrepancia", "fuera de validez", "viola", "incompleto", "no cumple", "no calibrable",
                            "posible", "pocas pruebas", "días: el desgaste", "no es confiable")):
        return "ALERTA"
    if any(k in t for k in ("no cargad", "se asume", "se usa", "por defecto", "estimado", "no especificado")):
        return "SUPUESTO"
    return "INFO"


CONSECUENCIA_FALTANTE = {
    "longitud_horizontal_ft": "sin L, h, Kh y Kv no se usa Joshi: la IPR se toma del IP del Cierre Mensual.",
    "espesor_neto_ft": "sin L, h, Kh y Kv no se usa Joshi: la IPR se toma del IP del Cierre Mensual.",
    "kh_md": "sin L, h, Kh y Kv no se usa Joshi: la IPR se toma del IP del Cierre Mensual.",
    "kv_md": "sin L, h, Kh y Kv no se usa Joshi: la IPR se toma del IP del Cierre Mensual.",
    "tvd_arena_ft": "se asume TVD arena = TVD bomba, es decir Pwf = PIP (sin columna de fluido entre bomba y arena).",
    "md_bomba_ft": "se asume MD = TVD (tramo vertical hasta la bomba): subestima la fricción si el pozo está desviado.",
    "diametro_interno_tubing_in": "se asume 2.992 in (tubing 3-1/2\"): cambia la fricción anular y el torque.",
    "diametro_cabilla_in": "se asume 1.0 in: cambia la fricción anular y el torque viscoso.",
    "torque_max_cabilla_ftlb": "el candado de torque queda NO EVALUADO (o solo con el torque máximo de la bomba, si existe).",
    "delta_p_max_psi": "el candado de ΔP del estator queda NO EVALUADO: el resultado se declara INCOMPLETO.",
    "torque_max_bomba_ftlb": "el candado de torque usa solo el máximo de cabilla.",
    "api_diluente": "se estima por balance con el °API de la mezcla del VOX, o se asume 42 °API.",
    "punto_inyeccion_diluente": "se asume FONDO (la bomba maneja la mezcla diluida); si fuera SUPERFICIE cambia viscosidad y Fc.",
    "api_crudo": "se hereda del laboratorio de la arena; sin laboratorio se asume 9 °API.",
    "tyac_f": "sin Tyac no se puede resolver el PVT sintético ni el perfil térmico.",
    "presion_estatica_psi": "se toma del Cierre Mensual o del REPORTE (P YAC).",
    "tcabezal_f": "se toma de T LÍNEA del REPORTE o se asume 85 °F.",
    "visc_diluente_cp": "se estima con Beggs-Robinson a partir del °API del diluente.",
    "caudal_diluente_bpd": "se toma de las pruebas VOX; sin dato se asume que no hay diluente.",
    "rpm_max": "se usa el RPM máximo del variador (Configuración).",
}


def construir_comentarios(db: BaseDatos, an: Analisis) -> List[Comentario]:
    """Reúne, por pozo, todo lo que falta, se asumió o conviene verificar, para mostrarlo dentro de la aplicación."""
    out: List[Comentario] = []
    vistos: set = set()

    def add(nivel: str, texto: str, modulo: Optional[str] = None):
        k = texto.strip()
        if k and k not in vistos:
            vistos.add(k)
            out.append(Comentario(nivel, k, modulo or _modulo_de(k)))

    if an.estado != "OK":
        add("FALTA", an.error or "No se pudo analizar el pozo.", "DATOS")
    # 1) Campos obligatorios / recomendados sin cargar
    try:
        for mod, items in db.campos_faltantes(an.id_pozo).items():
            for it in items:
                cons = CONSECUENCIA_FALTANTE.get(it["campo"], "el módulo usa un valor por defecto o no puede calcular.")
                nivel = "FALTA" if it["nivel"] == "OBLIGATORIO" else "SUPUESTO"
                add(nivel, f"{'Falta' if nivel == 'FALTA' else 'No especificado'}: {it['etiqueta']}"
                           f"{(' (' + it['unidad'] + ')') if it['unidad'] else ''} — {it['nivel'].lower()} para {mod}. {cons}", mod)
    except Exception:
        pass
    # 2) Avisos de los módulos de cálculo
    if an.pozo is not None:
        cubiertos = ("MD de la bomba no cargado", "TVD de la arena no cargado", "ID del tubing no cargado",
                     "Diámetro de cabilla no cargado", "Falta ΔP máximo", "Falta torque máximo")   # ya están como «Falta: …»
        for a in an.pozo.par.avisos:
            if not a.startswith(cubiertos):
                add(_nivel_de(a), a)
    if an.perfil is not None:
        for a in an.perfil.advertencias:
            add(_nivel_de(a), a, "PVT")
        if an.perfil.cotejo is not None:
            tb = an.perfil.cotejo.tabla
            if (tb[(tb["propiedad"] == "bo") & (tb["correlacion"] == "LOPEZ_CASTILLO_ROJAS")]["nota"].astype(str)
                    .str.contains("incompleta")).any():
                add("INFO", "La ecuación de Bo de López-Castillo-Rojas (lámina 20) da valores < 1: se excluye del cálculo. "
                            "Consulte la ecuación completa.", "PVT")
            co = tb[(tb["propiedad"] == "co") & tb["seleccionada"]]
            if len(co) and float(co["eap_sel_pct"].iloc[0]) > 25:
                add("INFO", f"La compresibilidad Co por correlación tiene EAP {float(co['eap_sel_pct'].iloc[0]):.0f} % contra el laboratorio "
                            "(se usa la tabla de laboratorio si existe).", "PVT")
        if an.perfil.origen == "NIVEL_3_SINTETICO":
            add("ALERTA", "PVT SINTÉTICO (Nivel 3): sin laboratorio para la arena; precisión menor. Cargue una muestra de laboratorio.", "PVT")
    if an.fc is not None:
        if an.fc.etiqueta_ui:
            add("ALERTA", an.fc.etiqueta_ui + ": el Fc es estimado, no medido.", "FC")
        for m in an.fc.mensajes:
            add(_nivel_de(m), m, "FC")
    if an.opt is not None:
        for m in an.opt.mensajes + an.opt.advertencias:
            add(_nivel_de(m), m)
    if an.pozo is not None and an.pozo.k_torque >= 20:
        add("ALERTA", f"El torque medido supera con holgura al modelado (factor de calibración k = {an.pozo.k_torque:.0f}): "
                      "verifique la lectura de torque, el diámetro de cabilla/tubing y la viscosidad del fluido.", "BOMBA")
    # 3) Chequeos de datos
    try:
        rep = db.leer_tabla("reporte_estado", orden="fecha_reporte DESC").drop_duplicates("id_pozo")
        dup = rep.dropna(subset=["torque_lbft", "amp"]).groupby(["torque_lbft", "amp"])["id_pozo"].apply(list)
        for (tq, amp), pozos in dup.items():
            if len(pozos) > 1 and an.id_pozo in pozos:
                otros = ", ".join(p for p in pozos if p != an.id_pozo)
                add("ALERTA", f"Torque ({tq:g} ft·lb) y amperaje ({amp:g} A) idénticos en {an.id_pozo} y {otros}: "
                              "probable dato duplicado en el REPORTE; verifique el original.", "DATOS")
    except Exception:
        pass
    try:
        pr = db.leer_tabla("pruebas_pozo", "id_pozo=? AND api_mezcla IS NOT NULL", (an.id_pozo,))
        if len(pr):
            add("INFO", "El °API de las pruebas VOX corresponde a la MEZCLA crudo+diluente; el programa usa el °API del crudo "
                        "(laboratorio/arena).", "PVT")
    except Exception:
        pass
    if an.sensor is not None and an.sensor.get("disponible"):
        e1, e2 = an.sensor["eap_pip_pct"], an.sensor["eap_pd_pct"]
        add("ALERTA" if max(e1, e2) > 30 else "INFO",
            f"Validación con sensor de fondo ({an.sensor['n']} registros): error de PIP {e1:.0f} %, error de Pdescarga {e2:.0f} % "
            "(bomba anterior inferida; resultado indicativo).", "VLP")
    elif an.sensor is not None and an.sensor.get("motivo"):
        add("INFO", "Validación con sensor: " + an.sensor["motivo"], "VLP")
    if an.opt is not None and an.opt.pip_min_usada and an.pozo is not None and an.pozo.par.pwf_optima_empresa:
        if an.pozo.par.pwf_optima_empresa < an.opt.pip_min_usada:
            add("ALERTA", f"Criterios en conflicto: la Pwf óptima de la empresa ({an.pozo.par.pwf_optima_empresa:g} psi) es menor que la "
                          f"PIP mínima del candado ({an.opt.pip_min_usada:g} psi). Decide which one prevails.", "OPT")
    orden = {"FALTA": 0, "ALERTA": 1, "SUPUESTO": 2, "INFO": 3}
    return sorted(out, key=lambda c: orden[c.nivel])


class Servicios:
    """Lógica de la aplicación sin ventanas: base de datos, cálculos y caché de análisis."""

    def __init__(self, ruta_db: Optional[str] = None, bitacora: Optional[Bitacora] = None):
        self.bit = bitacora or obtener_bitacora()
        self.db = BaseDatos(ruta_db, self.bit)
        self.bit.adjuntar_db(self.db)               # la bitácora se guarda en la tabla `bitacora`
        self.cache: Dict[str, Analisis] = {}
        self.sens: Dict[str, Any] = {}                 # {pozo: ResultadoSensibilidad}
        self.version_datos = 1                          # sube cada vez que cambian datos o configuración
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ datos
    def pozos(self) -> List[str]:
        d = self.db.listar_pozos()
        return list(d["id_pozo"]) if len(d) else []

    def importar(self, rutas: List[str]):
        res = IngestorExcel(self.db, self.bit).importar(rutas)
        self.datos_cambiaron()
        return res

    def datos_cambiaron(self):
        """Marca los cálculos como NO actualizados (no borra nada: se siguen viendo hasta recalcular)."""
        with self.lock:
            self.version_datos += 1

    def desactualizado(self, id_pozo: str) -> bool:
        an = self.obtener(id_pozo)
        return an is None or an.version != self.version_datos

    def estado_archivos(self) -> List[Dict[str, Any]]:
        """Un registro por archivo de datos: clave, nombre, descripción, cargado (bool) y detalle."""
        def n(sql: str) -> int:
            try:
                return int(self.db.consultar(sql).iloc[0, 0])
            except Exception:
                return 0
        rep = n("SELECT COUNT(*) FROM reporte_estado")
        vox = n("SELECT COUNT(*) FROM pruebas_pozo WHERE fuente='VOX'")
        tan = n("SELECT COUNT(*) FROM pruebas_pozo WHERE fuente='TANQUE'")
        cie = n("SELECT COUNT(*) FROM cierre_mensual")
        sen = n("SELECT COUNT(*) FROM sensor_fondo")
        geo = n("SELECT COUNT(*) FROM geometria_pozo")
        cat = n("SELECT COUNT(*) FROM catalogo_bombas")
        pvt = n("SELECT COUNT(*) FROM pvt_laboratorio")
        return [
            dict(clave="reporte", nombre="REPORTE diario", desc="Estado de cada pozo, bomba, RPM, torque, BSW. Si el mismo archivo trae la pestaña de pruebas VOX, también se cargan.", cargado=rep > 0, detalle=f"{rep} filas · pruebas VOX: {vox}"),
            dict(clave="cierre", nombre="Cierre mensual", desc="IP, Qo máx., potencial, PIP y P* por pozo del último cierre.", cargado=cie > 0, detalle=f"{cie} filas"),
            dict(clave="tanque", nombre="Pruebas de tanque", desc="Pruebas de producción medidas en tanque (si no vienen en el REPORTE).", cargado=tan > 0, detalle=f"{tan} pruebas"),
            dict(clave="vox", nombre="Pruebas VOX / multifásico", desc="Solo si las pruebas VOX están en un archivo aparte.", cargado=vox > 0, detalle=f"{vox} pruebas"),
            dict(clave="sensor", nombre="Sensor de fondo", desc="Presión de descarga/succión medida por sensor.", cargado=sen > 0, detalle=f"{sen} filas"),
            dict(clave="geometria", nombre="Bombas y geometría", desc="Catálogo de bombas (desplazamiento, ΔP, torque) y geometría de pozos (tubing, cabilla, TVD, Joshi).", cargado=(geo > 0 or cat > 0), detalle=f"{cat} bombas · {geo} pozos con geometría"),
            dict(clave="pvt", nombre="PVT de laboratorio", desc="Hojas PVT_LAB_CAB / PUNTOS (viene una muestra precargada).", cargado=pvt > 0, detalle=f"{pvt} muestras"),
        ]

    def nuevo_proyecto(self):
        """Análisis desde cero: borra lo importado de los Excel y los cálculos; conserva configuración, catálogo y PVT."""
        self.db.vaciar_datos_importados()
        self.db.ejecutar("DELETE FROM pozos")           # la lista de pozos se reconstruye con los archivos que se carguen
        with self.lock:
            self.cache.clear()
            self.sens.clear()
        self.datos_cambiaron()

    def sensibilidad(self, id_pozo: str, pip_min: Optional[float] = None, progreso=None, cancelado=None):
        an = self.obtener(id_pozo)
        if an is None or an.estado != "OK" or an.pozo is None:
            raise DatosInsuficientes(f"{id_pozo}: primero calcule el pozo (faltan datos o no está calculado).")
        res = _sensibilidad(OptimizadorVFD(self.db, self.bit), an.pozo, pip_min, progreso=progreso, cancelado=cancelado)
        res.version_datos = self.version_datos
        with self.lock:
            self.sens[id_pozo] = res
        return res

    def informe_pdf(self, ruta: str, progreso=None, cancelado=None):
        from informe_pdf import generar_informe
        return generar_informe(self, ruta, dict(self.sens), progreso, cancelado)

    def exportar_plantilla(self, ruta: str) -> Path:
        return exportar_plantilla_manual(ruta, self.db)

    def estado_manual(self, entidad: str, clave: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """(registro guardado sin defectos, registro con defectos) de una entidad manual."""
        return (self.db.leer_manual(entidad, clave, aplicar_defectos=False),
                self.db.leer_manual(entidad, clave, aplicar_defectos=True))

    def origen_campo(self, entidad: str, clave: Dict[str, Any], campo: str) -> Tuple[str, str]:
        """(tipo, procedencia) de un campo manual: DATO (con su origen) o ASUMIDO."""
        reg = self.db.leer_manual(entidad, clave, aplicar_defectos=False)
        if reg and reg.get(campo) is not None:
            return T_DATO, f"{reg.get('origen', '?')} {str(reg.get('actualizado', ''))[:10]}".strip()
        return T_ASUM, "no cargado"

    # ---------------------------------------------------------------- análisis
    def analizar(self, id_pozo: str, pip_min: Optional[float] = None) -> Analisis:
        """Resuelve PVT, calibra Fc, simula el nodal y optimiza las RPM de un pozo. Nunca lanza: devuelve el estado."""
        an = Analisis(id_pozo=id_pozo, hora=datetime.now().strftime("%H:%M:%S"), pip_min=pip_min, version=self.version_datos)
        opt = OptimizadorVFD(self.db, self.bit)          # instancias nuevas = cachés frescos (por si cambió algún dato)
        cal = opt.cal
        try:
            pozo, fcr = cal.pozo_calibrado(id_pozo)
            an.pozo, an.fc, an.perfil = pozo, fcr, pozo.perfil
            an.opt = opt.optimizar(id_pozo, pip_min, pozo=pozo, fcr=fcr)
            an.barrido = opt.barrido_pip_min(id_pozo, pozo=pozo)
            an.hist_fc = cal.serie_historica(id_pozo)
            an.sensor = cal.validar_contra_sensor(id_pozo)
            an.curva_ipr = pozo.ipr.curva(70)
            if pozo.par.rpm_actual:
                an.sim_actual = pozo.simular(pozo.par.rpm_actual)
            if an.opt.rpm_optima:
                an.sim_opt = pozo.simular(an.opt.rpm_optima)
        except DatosInsuficientes as e:
            an.estado, an.error = "DATOS_INSUFICIENTES", str(e)
            self.bit.alerta(MOD, f"Análisis incompleto: {e}", id_pozo)
        except Exception as e:                              # error inesperado: se informa, no se cierra la app
            an.estado, an.error = "ERROR", f"{type(e).__name__}: {e}"
            self.bit.error(MOD, f"Error inesperado analizando {id_pozo}: {traceback.format_exc(limit=4)}", id_pozo)
        an.comentarios = construir_comentarios(self.db, an)
        with self.lock:
            self.cache[id_pozo] = an
        return an

    def analizar_todos(self, pip_min: Optional[float] = None, progreso: Optional[Callable[[int, int, str], None]] = None,
                       ids: Optional[List[str]] = None, cancelado: Optional[Callable[[], bool]] = None,
                       al_terminar_pozo: Optional[Callable[[Analisis], None]] = None):
        ids = list(ids) if ids else self.pozos()
        for i, pz in enumerate(ids, 1):
            if cancelado and cancelado():
                break
            if progreso:
                progreso(i - 1, len(ids), f"Calculando {pz}…")
            an = self.analizar(pz, pip_min)
            if al_terminar_pozo:
                al_terminar_pozo(an)
        if progreso:
            progreso(len(ids), len(ids), "Listo")

    def obtener(self, id_pozo: str) -> Optional[Analisis]:
        with self.lock:
            return self.cache.get(id_pozo)

    # --------------------------------------------------------------- resúmenes
    def tabla_resumen(self) -> pd.DataFrame:
        filas = []
        for pz in self.pozos():
            an = self.obtener(pz)
            b = self.db.bomba_actual(pz) or {}
            fila = dict(Pozo=pz, Arena=self.db.arena_de(pz) or "—", Bomba=f"{b.get('marca', '—')} {b.get('modelo', '')}".strip(),
                        PVT="—", Fc="—", RPM_actual="—", RPM_optima="—", Qo_actual="—", Qo_optimo="—", Estado="sin analizar",
                        Calculo="sin calcular")
            if an is not None:
                fila["Calculo"] = f"{an.hora} " + ("(al día)" if an.version == self.version_datos else "⚠ DESACTUALIZADO")
                fila["Estado"] = {"OK": "OK", "DATOS_INSUFICIENTES": "faltan datos", "ERROR": "error"}[an.estado]
                if an.perfil is not None:
                    fila["PVT"] = {"NIVEL_1_POZO": "N1 propio", "NIVEL_2_ARENA": "N2 arena", "NIVEL_3_SINTETICO": "N3 sintético"}[an.perfil.origen]
                if an.fc is not None:
                    fila["Fc"] = fmt(an.fc.fc, 2) + ("*" if an.fc.etiqueta_ui else "")
                if an.opt is not None:
                    fila["RPM_actual"], fila["RPM_optima"] = fmt(an.opt.rpm_actual, 0), fmt(an.opt.rpm_optima, 0)
                    fila["Qo_actual"], fila["Qo_optimo"] = fmt(an.opt.qo_actual, 0), fmt(an.opt.qo_optimo, 0)
                    if an.opt.estado == "SIN_SOLUCION_SEGURA":
                        fila["Estado"] = "sin solución segura"
                    elif not an.opt.completo:
                        fila["Estado"] = "incompleto"
            filas.append(fila)
        return pd.DataFrame(filas)

    def curvas_pvt(self, an: Analisis) -> Optional[Dict[str, Any]]:
        """Datos para los gráficos de PVT: viscosidad vs T (modelo y laboratorio) y Rs/Bo vs P."""
        per = an.perfil
        if per is None:
            return None
        T = np.linspace(80.0, 260.0, 60)
        P = np.linspace(100.0, 3000.0, 60)
        out: Dict[str, Any] = dict(T=T, P=P, mu_vivo=np.asarray(per.mu_oil(per.pb_psia, T), float),
                                   mu_muerto=np.asarray(per.mu_muerto(T), float), rs=np.asarray(per.rs(P), float),
                                   bo=np.asarray(per.bo(P), float), pb=per.pb_psia, tyac=per.tyac_f, lab_muerto=None, lab_vivo=None)
        m = per.muestra
        if m is not None and len(m.puntos):
            d = m.puntos[m.puntos["tipo"] == "MUERTO"].dropna(subset=["temp_f", "visc_cp"])
            out["lab_muerto"] = (d["temp_f"].to_numpy(float), d["visc_cp"].to_numpy(float))
            v = m.puntos[m.puntos["tipo"] == "VIVO"].dropna(subset=["temp_f", "presion_psi", "visc_cp"])
            if len(v):
                v = v.sort_values("presion_psi").groupby("temp_f").first().reset_index()
                out["lab_vivo"] = (v["temp_f"].to_numpy(float), v["visc_cp"].to_numpy(float), v["presion_psi"].to_numpy(float))
        return out

    # ------------------------------------------------------------ configuración
    def items_config(self) -> List[Dict[str, Any]]:
        out = []
        for k, (v, d) in CONFIG_DEFECTO.items():
            out.append(dict(clave=k, valor=self.db.get_config(k), defecto=v, desc=d, grupo="General / operación"))
        for k, (v, d) in CONFIG_NODAL.items():
            out.append(dict(clave=k, valor=cfg(self.db, k), defecto=v, desc=d, grupo="Modelo nodal (físico)"))
        return out

    def guardar_config(self, clave: str, valor: str) -> Optional[str]:
        """Valida y guarda un parámetro. Devuelve un mensaje de error o None."""
        ref = (CONFIG_DEFECTO.get(clave) or CONFIG_NODAL.get(clave))[0]
        if isinstance(ref, (int, float)):
            v = parsear_numero(valor)
            if np.isnan(v):
                return f"'{valor}' no es un número válido."
            self.db.set_config(clave, v)
        else:
            self.db.set_config(clave, str(valor).strip())
        self.cache.clear()
        return None


# =====================================================================================
# 2. TRAZABILIDAD DE RESULTADOS (botón «?»)
# =====================================================================================
@dataclass
class Fila:
    nombre: str
    valor: str
    unidad: str
    tipo: str           # T_DATO | T_CONST | T_PARAM | T_ASUM | T_CALC
    origen: str = ""


@dataclass
class Ayuda:
    titulo: str
    que_es: str
    como_sale: str
    valores: List[Fila] = field(default_factory=list)
    supuestos: List[str] = field(default_factory=list)
    verificar: List[str] = field(default_factory=list)
    donde: str = ""


def ayuda_a_texto(a: Ayuda) -> str:
    """Versión en texto plano de una ayuda (para copiar o anexar a un informe)."""
    L = [a.titulo.upper(), "=" * len(a.titulo), "", "QUÉ ES", a.que_es, "", "DE DÓNDE SALE", a.como_sale, "", "VALORES USADOS"]
    for f in a.valores:
        L.append(f"  [{f.tipo:<10}] {f.nombre}: {f.valor} {f.unidad}".rstrip() + (f"   ({f.origen})" if f.origen else ""))
    if a.supuestos:
        L += ["", "SUPUESTOS Y LÍMITES"] + [f"  - {s}" for s in a.supuestos]
    if a.verificar:
        L += ["", "QUÉ VERIFICAR"] + [f"  - {s}" for s in a.verificar]
    if a.donde:
        L += ["", f"CÓDIGO: {a.donde}"]
    return "\n".join(L)


def _geo(sv: "Servicios", id_pozo: str, campo: str, nombre: str, valor: Any, unidad: str, nd: int = 1) -> Fila:
    ent = "geometria_pozo"
    tipo, org = sv.origen_campo(ent, {"id_pozo": id_pozo}, campo)
    return Fila(nombre, fmt(valor, nd), unidad, tipo, org)


def _flu(sv: "Servicios", id_pozo: str, campo: str, nombre: str, valor: Any, unidad: str, nd: int = 1) -> Fila:
    tipo, org = sv.origen_campo("fluidos_pozo", {"id_pozo": id_pozo}, campo)
    return Fila(nombre, fmt(valor, nd), unidad, tipo, org)


def _nombre_sel(clave: str) -> str:
    from motor_pvt import NOMBRES
    for pref, txt in (("CADENA_", "cadena "), ("BALANCE_", "balance de masa + Bo ")):
        if clave.startswith(pref):
            return txt + NOMBRES.get(clave[len(pref):], clave[len(pref):])
    return NOMBRES.get(clave, clave)


def _ay_guia(an, sv) -> Ayuda:
    v = [Fila(t, "ejemplo", "", t, d) for t, d in LEYENDA_TIPOS.items()]
    return Ayuda(
        "Cómo se calcula todo (guía general)",
        "Programa local que estima la presión de fondo fluyente (Pwf) de forma indirecta y busca las RPM del variador que maximizan el "
        "caudal de petróleo cumpliendo cuatro candados de seguridad, en pozos horizontales de crudo extrapesado con BCP.",
        "1) Ingesta: lee los Excel (REPORTE, Cierre, Pruebas de tanque, VOX, Sensor) y los formularios.\n"
        "2) PVT: laboratorio propio → laboratorio de la arena → synthetic extra-heavy PVT; cotejo de correlaciones por EAP.\n"
        "3) IPR (oferta): Joshi + Vogel/Bendakhlia-Aziz, o el IP del Cierre si falta geometría.\n"
        "4) Bomba: q = Fc · capacidad · RPM; el yacimiento debe aportar ese caudal, lo que fija Pwf (IPR invertida).\n"
        "5) VLP (demanda): desde el cabezal baja hasta la bomba: Pdescarga = Pwh + ΔP fricción + P hidrostática.\n"
        "6) ΔP bomba = Pdescarga − PIP;  PIP = Pwf − gradiente × (TVD arena − TVD bomba).\n"
        "7) Fc: se calibra con pruebas físicas posteriores a la bomba actual (Ruta A) o se estima (Ruta B).\n"
        "8) Optimizador: máximo Qo con PIP ≥ mínima, torque ≤ máximo, ΔP ≤ máximo del estator y 15–60 Hz.",
        v,
        ["Unidades de campo: psia, °F, ft, bpd, cP, md, scf/STB, ft·lb.",
         "Un candado sin dato (ΔP máx., torque máx.) queda en GRIS y el resultado se marca INCOMPLETO: no es una recomendación segura."],
        ["Lea las «Notas del analista» de cada pestaña: allí se listan los datos que faltan y lo que se asumió."],
        "motor_pvt.py · motor_nodal.py · calibracion_fc.py · optimizador_vfd.py")


def _sin_datos(titulo: str, an) -> Ayuda:
    msg = "Aún no hay resultado para este pozo."
    if an is not None and an.error:
        msg = f"El pozo no pudo analizarse: {an.error}"
    return Ayuda(titulo, msg, "Cargue los datos faltantes (pestaña Datos) y vuelva a analizar.")


def _ay_pvt_origen(an, sv) -> Ayuda:
    per, m = an.perfil, an.perfil.muestra
    par = an.pozo.par
    niv = {"NIVEL_1_POZO": "Nivel 1 — PVT propio del pozo", "NIVEL_2_ARENA": "Nivel 2 — PVT heredado de la arena",
           "NIVEL_3_SINTETICO": "Nivel 3 — synthetic extra-heavy PVT"}[per.origen]
    if per.origen == "NIVEL_1_POZO":
        why = f"Existe la muestra de laboratorio {m.id_muestra} cuyo pozo de origen es {an.id_pozo}."
    elif per.origen == "NIVEL_2_ARENA":
        why = (f"No hay muestra propia. Existe la muestra {m.id_muestra} (pozo {m.pozo_origen}) de la misma arena [{m.arena}]: se heredó "
               f"y se ajustó por la temperatura de yacimiento de este pozo ({per.tyac_f:g} °F).")
    else:
        why = "No hay muestra de laboratorio para la arena del pozo: se generó PVT sintético con correlaciones de crudo extrapesado de extra-heavy oil fields."
    v = [Fila("Arena del pozo", par.arena or "—", "", T_DATO, "tabla pozos / REPORTE"),
         Fila("Muestras de laboratorio en la base", str(len(sv.db.listar_pvt_lab())), "", T_DATO, "pestaña Datos → PVT"),
         Fila("Muestra usada", m.id_muestra if m else "ninguna (sintético)", "", T_CALC, "ResolverPVT"),
         _flu(sv, an.id_pozo, "api_crudo", "°API del crudo usado", per.api, "°API"),
         _flu(sv, an.id_pozo, "sgg", "Gravedad específica del gas γg (aire = 1)", per.sgg, "", 2),
         _geo(sv, an.id_pozo, "tyac_f", "Temperatura de yacimiento", per.tyac_f, "°F"),
         Fila("Presión estática P*", fmt(per.p_estatica_psi, 0), "psi", T_DATO, "Geometría / Cierre / REPORTE")]
    return Ayuda(niv, "Indica de dónde salen las propiedades del petróleo (Pb, Rs, Bo, densidad, viscosidad) de este pozo.",
                 why + "\n\nRegla de decisión (en este orden): 1) muestra con pozo de origen = este pozo; 2) muestra de la misma arena; "
                 "3) PVT sintético.\nTexto registrado en la bitácora: «Pozo sin muestra PVT propia — Propiedades generadas mediante: "
                 "Heredado de Arena [X] / Synthetic extra-heavy PVT».",
                 v, ["La asignación pozo→arena (Oligoceno / Arenas Basales) viene del REPORTE/Cierre: si está mal, se hereda el laboratorio equivocado.",
                     "γg usa 0.64 por defecto si no se cargó (default value)."],
                 ["Confirme con geología la arena de cada pozo.", "Cuando lleguen nuevos laboratorios, cárguelos y vuelva a analizar: pueden cambiar el nivel."],
                 "motor_pvt.py → ResolverPVT.resolver()")


def _ay_pvt_pb(an, sv) -> Ayuda:
    per, m = an.perfil, an.perfil.muestra
    sel = per.sel
    v = [Fila("Pb (presión de burbuja) usada", fmt(per.pb_psia, 0), "psia", T_CALC, ""),
         Fila("Rs a Pb (gas en solución)", fmt(per.rs_b, 1), "scf/STB", T_DATO if m else T_CALC, "laboratorio" if m else "correlación"),
         Fila("Bo a Pb", fmt(per.bo_b, 4), "bbl/STB", T_CALC, "anclado al laboratorio" if m else "correlación"),
         Fila("Correlación de Pb", _nombre_sel(sel["pb"]), "", T_CALC, "menor EAP contra el laboratorio" if m else "prior/EAP global"),
         Fila("Correlación de Rs", _nombre_sel(sel["rs"]), "", T_CALC, ""),
         Fila("Correlación de Bo", _nombre_sel(sel["bo"]), "", T_CALC, "")]
    if m:
        v += [Fila("Pb de laboratorio", fmt(m.pb, 0), "psia", T_DATO, m.informe),
              Fila("Tyac de laboratorio", fmt(m.tyac, 0), "°F", T_DATO, m.informe),
              Fila("Bo de laboratorio a Pb", fmt(m.bo_pb, 4), "bbl/STB", T_DATO, m.informe)]
        como = (f"Pb = Pb de laboratorio × [Pb_corr(Tyac del pozo) / Pb_corr(Tyac del laboratorio)] con la correlación de menor EAP "
                f"({_nombre_sel(sel['pb'])}). Rs y Bo se anclan a los valores medidos; las correlaciones elegidas solo aportan la "
                "dependencia con P y T (factores k = valor medido / valor de la correlación en el punto de anclaje).")
    else:
        modo = str(sv.db.get_config("pvt_nivel3_modo"))
        como = ("Sin laboratorio: " + ("se asume el yacimiento SATURADO (Pb ≈ P*) y Rs(Pb) sale de la correlación."
                                         if modo == "SATURADO_P_ESTATICA" else
                                         "Rs = mín(RGP, 110) y Pb sale de la correlación.") + f" Modo configurado: {modo}.")
        v.append(Fila("Modo PVT nivel 3", modo, "", T_PARAM, "Configuración"))
    return Ayuda("Pb, Rs y Bo (anclas del PVT)", "Presión de burbuja, gas en solución y factor volumétrico del petróleo a esa presión: "
                 "puntos de partida de todo el PVT.", como, v,
                 ["En Nivel 3 asumir Pb ≈ P* es una hipótesis: si el yacimiento está subsaturado el Pb real es menor.",
                  "El Bo de López-Castillo-Rojas se excluye siempre (su ecuación impresa da Bo < 1)."],
                 ["Consulte la ecuación completa de Bo de López-Castillo-Rojas (lámina 20).",
                  "Compare Pb y Rs con el análisis PVT de su propio pozo cuando lo tenga."], "motor_pvt.py → PerfilPVT, cotejar_muestra()")


def _fila_cotejo(an, prop) -> Optional[Tuple[str, float, float, int]]:
    c = an.perfil.cotejo
    if c is None:
        return None
    t = c.tabla[(c.tabla["propiedad"] == prop) & c.tabla["seleccionada"]]
    if t.empty:
        return None
    r = t.iloc[0]
    return r["nombre"], float(r["eap_sel_pct"]), float(r["sesgo_pct"]), int(r["n"])


def _ay_pvt_visc(an, sv) -> Ayuda:
    per = an.perfil
    mu_v, mu_m = float(per.mu_oil(per.pb_psia, per.tyac_f)), float(per.mu_muerto(per.tyac_f))
    v = [Fila("μ crudo vivo a Pb y Tyac", fmt(mu_v, 0), "cP", T_CALC, ""), Fila("μ crudo muerto a Tyac", fmt(mu_m, 0), "cP", T_CALC, ""),
         Fila("Método μ muerto", "tabla de laboratorio" if per.usa_lab_mu_muerto else _nombre_sel(per.sel["mu_muerto"]), "", T_CALC, ""),
         Fila("Método μ vivo", "tabla de laboratorio" if per.usa_lab_mu_vivo else _nombre_sel(per.sel["mu_vivo"]), "", T_CALC, "")]
    for prop, nom in (("mu_muerto", "EAP μ muerto"), ("mu_vivo", "EAP μ vivo")):
        r = _fila_cotejo(an, prop)
        if r:
            v.append(Fila(nom, fmt(r[1], 1), "%", T_CALC, f"{r[0]}, n={r[3]}, sesgo {r[2]:+.1f} %"))
    return Ayuda("Viscosidad del crudo (μ)", "Viscosidad del petróleo sin diluente ni agua. Define la fricción en el tubing, el torque y la dilución necesaria.",
                 "Con laboratorio: se interpola ln μ contra 1/T (dentro del rango medido) y contra P; fuera del rango de temperatura se extrapola "
                 "con Walther (ASTM D341) usando los 3 puntos más cercanos. Para T menor a la menor temperatura medida con gas (130 °F) se usa "
                 "μ muerto(T) × (μ vivo/μ muerto a 130 °F). Para P < Pb se mantiene μ(Pb). Se elige tabla o correlación por menor EAP "
                 "(validación cruzada leave-one-temperature-out, ventana operativa T ≤ 160 °F).",
                 v, ["A 85–110 °F (cabezal–yacimiento) la viscosidad es extrapolada: el laboratorio mide desde 110–115 °F.",
                     "Las correlaciones de Kartoatmodjo, Egbogah y Beggs-Robinson fallan 70–200 % en estos crudos extrapesados."],
                 ["Un laboratorio con viscosidad a 85–100 °F mejoraría mucho la precisión de la VLP."], "motor_pvt.py → LabViscosidad, PerfilPVT.mu_oil()")


def _ay_pvt_mezcla(an, sv) -> Ayuda:
    par, per = an.pozo.par, an.perfil
    s = an.sim_actual
    if not s or par.qdil <= 0:
        return Ayuda("Mezcla con diluente (Lederer)", "Viscosidad del crudo diluido.", "Este pozo no tiene diluente cargado (caudal 0): no aplica.")
    mz = per.mezcla_con_diluente(per.pb_psia, s["t_bomba_f"], s["qo_bnpd"], par.qdil, par.api_dil, par.visc_dil)
    api_t, api_o = sv.origen_campo("fluidos_pozo", {"id_pozo": an.id_pozo}, "api_diluente")
    v = [Fila("Caudal de petróleo qo", fmt(s["qo_bnpd"], 0), "BNPD", T_CALC, "nodal a RPM actuales"),
         _flu(sv, an.id_pozo, "caudal_diluente_bpd", "Caudal de diluente qd", par.qdil, "BDNPD"),
         Fila("Fracción de diluente x = qd/(qo+qd)", fmt(mz["x_diluente"], 3), "", T_CALC, ""),
         Fila("°API del diluente", fmt(par.api_dil, 1), "°API", api_t, api_o if api_t == T_DATO else "estimado/por defecto"),
         Fila("μ del crudo a T de bomba", fmt(float(np.mean(mz["mu_crudo_cp"])), 0), "cP", T_CALC, ""),
         Fila("μ del diluente", fmt(float(np.mean(mz["mu_diluente_cp"])), 2), "cP", T_DATO if par.visc_dil else T_ASUM,
              "ficha cargada" if par.visc_dil else "Beggs-Robinson"),
         Fila("α de Shu", fmt(mz["alpha_shu"], 2), "", T_CALC, ""), Fila("μ de la mezcla", fmt(float(np.mean(mz["mu_mezcla_cp"])), 0), "cP", T_CALC, ""),
         Fila("17.04, 0.5237, 3.2745, 1.6316", "α = 17.04(ρo−ρd)^0.5237 ρo^3.2745 ρd^1.6316 / ln(μo/μd)", "", T_CONST, "Shu (1984)"),
         Fila("Punto de inyección", par.inyeccion, "", T_DATO if "punto_inyeccion_diluente" not in par.faltantes else T_ASUM, "")]
    return Ayuda("Mezcla con diluente (Lederer)", "Viscosidad del crudo después de mezclarlo con diluente liviano.",
                 "Lederer: ln μm = [xo/(xo+α·xd)]·ln μo + [α·xd/(xo+α·xd)]·ln μd, con fracciones volumétricas y α de Shu. "
                 "La mezcla alimenta la VLP (fricción y torque) cuando el diluente se inyecta al fondo.",
                 v, ["Se supone mezcla ideal (sin evaporación del diluente) y fracción volumétrica de tanque."]
                 + (["El °API/viscosidad del diluente no está cargado: se estimó. Es la mayor incertidumbre de la viscosidad de mezcla."] if api_t != T_DATO else []),
                 ["Cargue °API, viscosidad y punto de inyección del diluente (Datos → Fluidos)."], "motor_pvt.py → mezcla_lederer()")


def _ay_ipr(an, sv) -> Ayuda:
    ipr, par, per = an.pozo.ipr, an.pozo.par, an.perfil
    v = [Fila("Fuente de la IPR", ipr.fuente, "", T_CALC, "Joshi si hay L, h, Kh, Kv; si no, IP del Cierre"),
         Fila("Índice de productividad J", fmt(ipr.j, 3), "bpd/psi", T_CALC, ""),
         Fila("Caudal máximo (Pwf = 0)", fmt(ipr.qmax, 0), "BNPD", T_CALC, ""),
         Fila("Presión estática P*", fmt(par.p_est, 0), "psi", T_DATO, "Geometría / Cierre / REPORTE"),
         Fila("Presión de burbuja Pb", fmt(per.pb_psia, 0), "psia", T_CALC, "PVT"),
         Fila("V (Bendakhlia-Aziz)", fmt(ipr.V, 2), "", T_PARAM, "Configuración"), Fila("n (Bendakhlia-Aziz)", fmt(ipr.n, 2), "", T_PARAM, "Configuración"),
         Fila("IP del Cierre Mensual", fmt(par.ip_cierre, 3), "bpd/psi", T_DATO, "Cierre"),
         Fila("Skin calibrado", fmt(ipr.skin, 1), "", T_CALC if an.fc.ipr_calibrada else T_ASUM, "calibrado con PIP medida" if an.fc.ipr_calibrada else "0 por defecto"),
         Fila("Multiplicador de IP", fmt(ipr.mult, 2), "", T_CALC if an.fc.ipr_calibrada else T_ASUM, "")]
    if ipr.fuente == "JOSHI":
        g = par.geo
        v += [_geo(sv, an.id_pozo, "longitud_horizontal_ft", "Longitud horizontal L", g.get("longitud_horizontal_ft"), "ft", 0),
              _geo(sv, an.id_pozo, "espesor_neto_ft", "Espesor neto h", g.get("espesor_neto_ft"), "ft", 0),
              _geo(sv, an.id_pozo, "kh_md", "Permeabilidad horizontal Kh", g.get("kh_md"), "md", 0),
              _geo(sv, an.id_pozo, "kv_md", "Permeabilidad vertical Kv", g.get("kv_md"), "md", 0),
              Fila("Radio de drenaje r_eh", fmt(cfg(sv.db, "radio_drenaje_ft"), 0), "ft", T_PARAM, "Configuración"),
              Fila("Radio del pozo r_w", fmt(cfg(sv.db, "radio_pozo_ft"), 3), "ft", T_PARAM, "Configuración"),
              Fila("0.00708", "constante de Darcy en unidades de campo", "", T_CONST, "")]
        como = ("Joshi (1988): J = 0.00708·Kh·h / (μ·Bo·[ln((a+√(a²−(L/2)²))/(L/2)) + (β·h/L)·ln(β·h/(r_w(β+1))) + (β·h/L)·skin]), "
                "β = √(Kh/Kv), a = (L/2)·√(0.5+√(0.25+(2r_eh/L)⁴)). Para Pwf ≥ Pb la IPR es lineal (q = J·ΔP); por debajo de Pb se "
                "acopla la curva de Vogel/Bendakhlia-Aziz con pendiente continua en Pb (si n = 1): q/qmax = [1 − V(Pwf/Pr) − (1−V)(Pwf/Pr)²]ⁿ. "
                "Si P* ≤ Pb todo el rango es bifásico.")
    else:
        como = ("IPR de respaldo: J = IP del Cierre Mensual (bpd/psi). Misma forma compuesta (lineal sobre Pb, Vogel por debajo). "
                "Se usa porque faltan L, h, Kh o Kv.")
    return Ayuda("IPR — oferta del yacimiento", "Relación entre la presión de fondo fluyente y el caudal de petróleo que el yacimiento puede aportar.",
                 como, v, ["V=0.2 y n=1 equivalen a Vogel; Bendakhlia-Aziz da V y n según el factor de recobro (o 3 pruebas). Forma tomada de la tesis de Orocual; falta leer el artículo original."
                           " Con P* ≈ 400–550 psi y Pb 417–544 psi casi todo el pozo opera en la zona bifásica.",
                           "El IP del Cierre incluye la presión estática de esa fecha."],
                 ["Cargue L, h, Kh y Kv para usar Joshi.", "Compare J de Joshi con el IP del Cierre: si difieren >3× revise Kh, h o la viscosidad."],
                 "motor_nodal.py → IPR, construir_ipr()")


def _ay_vlp(an, sv) -> Ayuda:
    s, par, f = an.sim_actual, an.pozo.par, an.pozo
    if not s:
        return _sin_datos("Presión de descarga", an)
    v = [Fila("Presión de cabezal Pwh", fmt(par.pwh, 0), "psi", T_DATO, "REPORTE (P CABEZAL)"),
         Fila("ΔP por fricción en el tubing", fmt(s["dp_friccion_psi"], 0), "psi", T_CALC, "anular tubing-cabilla"),
         Fila("Presión hidrostática", fmt(s["dp_hidrostatica_psi"], 0), "psi", T_CALC, "ρ × 0.4335 × TVD"),
         Fila("Presión de descarga", fmt(s["p_descarga_psi"], 0), "psi", T_CALC, "suma"),
         Fila("Viscosidad media de la emulsión en el tubing", fmt(s["mu_media_cp"], 0), "cP", T_CALC, "PVT + Lederer + Pal&Rhodes"),
         Fila("Reynolds máximo", fmt(s["re_max"], 1), "", T_CALC, "flujo laminar si < 2100"),
         _geo(sv, an.id_pozo, "tvd_bomba_ft", "TVD de la bomba", par.tvd_bomba, "ft", 0),
         _geo(sv, an.id_pozo, "md_bomba_ft", "MD de la bomba", par.md_bomba, "ft", 0),
         _geo(sv, an.id_pozo, "diametro_interno_tubing_in", "ID del tubing", par.d_tub_in, "in", 3),
         _geo(sv, an.id_pozo, "diametro_cabilla_in", "Diámetro de la cabilla", par.d_cab_in, "in", 3),
         _geo(sv, an.id_pozo, "tcabezal_f", "Temperatura de cabezal", par.tcab, "°F"),
         _geo(sv, an.id_pozo, "tyac_f", "Temperatura de yacimiento", par.tyac, "°F"),
         Fila("BSW", fmt(par.bsw * 100, 2), "%", T_DATO, "REPORTE"),
         Fila("Factor de fricción de cabillas", fmt(f.f_fric, 2), "", T_PARAM, "Configuración"),
         Fila("φ100 de Pal & Rhodes", fmt(cfg(sv.db, "phi_100_pal_rhodes"), 2), "", T_PARAM, "SIN VERIFICAR"),
         Fila("Corte de agua de inversión", fmt(cfg(sv.db, "corte_agua_inversion"), 2), "", T_PARAM, "Configuración"),
         Fila("0.4335 psi/ft por g/cm³; 128/π", "gradiente del agua; fricción laminar anular", "", T_CONST, "")]
    return Ayuda("Presión de descarga de la bomba (VLP)", "Presión que debe vencer la bomba en su descarga para llevar el fluido hasta el cabezal.",
                 "Pdescarga = Pwh + ΔP fricción + P hidrostática. Se integra de arriba hacia abajo en 30 segmentos con perfil lineal de temperatura "
                 "Tcabezal → Tyac (a la profundidad de la bomba). En cada segmento: viscosidad del crudo (PVT a P y T locales) → mezcla con diluente "
                 "(Lederer) → emulsión con agua (Pal & Rhodes, con inversión de fases) → fricción laminar en el anular concéntrico "
                 "ΔP/L = 128·μ·Q / (π[(D⁴−d⁴) − (D²−d²)²/ln(D/d)]) y densidad de la mezcla para la columna.",
                 v, ["Flujo monofásico líquido (gas libre despreciado); fricción newtoniana (no se modela el comportamiento pseudoplástico).",
                     "La rotación de las cabillas y su excentricidad se agrupan en el factor de fricción (por defecto 1.0).",
                     "A 85–110 °F la viscosidad es extrapolada del laboratorio."],
                 ["Verifique ID del tubing, diámetro de cabilla y MD de la bomba.", "Compare Pdescarga con un registro de sensor posterior a la bomba actual."],
                 "motor_nodal.py → PozoNodal.vlp()")


def _ay_dp(an, sv) -> Ayuda:
    s, par = an.sim_actual, an.pozo.par
    if not s:
        return _sin_datos("ΔP de la bomba", an)
    v = [Fila("Presión de descarga", fmt(s["p_descarga_psi"], 0), "psi", T_CALC, ""), Fila("PIP (succión)", fmt(s["pip_psi"], 0), "psi", T_CALC, ""),
         Fila("ΔP bomba", fmt(s["dp_bomba_psi"], 0), "psi", T_CALC, "Pdescarga − PIP"),
         Fila("ΔP máximo del estator", fmt(par.dp_max_bomba, 0), "psi", T_DATO if par.dp_max_bomba else T_ASUM,
              "catálogo" if par.dp_max_bomba else "NO CARGADO: candado sin evaluar")]
    return Ayuda("ΔP de la bomba", "Diferencia de presión que la bomba genera entre su succión y su descarga.",
                 "Es un RESULTADO, no un dato: para unas RPM la bomba entrega q = Fc·cap·RPM; ese caudal fija Pwf por la IPR invertida, de ahí la PIP; "
                 "la VLP da la descarga y ΔP = Pdescarga − PIP. Se compara con el ΔP máximo del estator (candado 3).", v,
                 ["Si el modelo da ΔP irreales (miles de psi) suele indicar que PIP está mal estimada (IP, presión estática o Fc incorrectos)."],
                 ["Cargue el ΔP máximo del estator del catálogo del fabricante.", "Compare con el ΔP de operación observado en campo."], "motor_nodal.py → PozoNodal.simular()")


def _ay_torque(an, sv) -> Ayuda:
    s, par, f = an.sim_actual, an.pozo.par, an.pozo
    if not s:
        return _sin_datos("Torque", an)
    v = [Fila("Torque modelado total", fmt(s["torque_ftlb"], 0), "ft·lb", T_CALC, ""),
         Fila("  componente hidráulico ΔP·Vrev/(2π·η)", fmt(s["torque_hidraulico"], 0), "ft·lb", T_CALC, ""),
         Fila("  componente viscoso de cabillas (Couette)", fmt(s["torque_viscoso"], 0), "ft·lb", T_CALC, ""),
         Fila("Torque medido (REPORTE)", fmt(par.torque_medido, 0), "ft·lb", T_DATO, "REPORTE"),
         Fila("Factor k del torque viscoso", fmt(f.k_torque, 2), "", T_CALC, "calibrado contra el torque medido"),
         Fila("Eficiencia mecánica η", fmt(f.eta, 2), "", T_PARAM, "Configuración"),
         Fila("Desplazamiento por vuelta", fmt(par.vrev_cc, 1), "cc/rev", T_DATO, "catálogo (o cap × 110.4)"),
         Fila("Torque máx. cabilla", fmt(par.torque_max_cabilla, 0), "ft·lb", T_DATO if par.torque_max_cabilla else T_ASUM, "" if par.torque_max_cabilla else "NO CARGADO"),
         Fila("Torque máx. bomba", fmt(par.torque_max_bomba, 0), "ft·lb", T_DATO if par.torque_max_bomba else T_ASUM, "" if par.torque_max_bomba else "NO CARGADO"),
         Fila("8.0937e-4", "ft·lb por (psi·cc/rev): conversión hidráulica", "", T_CONST, "")]
    return Ayuda("Torque superficial", "Torque que el cabezal transmite a la sarta de cabillas.",
                 "T = ΔP·Vrev/(2π·η) + k·T_viscoso. T_viscoso = 4π·ω·R₁²R₂²/(R₂²−R₁²)·∫μ dL es el torque de la cabilla rotando en el fluido "
                 "viscoso del tubing. En crudo extrapesado ese término domina, por lo que k se calibra para igualar el torque MEDIDO a las RPM actuales.",
                 v, ["Si k sale muy grande (>20) el torque medido es mucho mayor que el modelado: puede haber fricción cabilla-tubing en la sección "
                     "desviada, viscosidad subestimada o una lectura distinta de ft·lb."],
                 ["Confirme las unidades y el punto de medición del torque (VFD vs cabezal).", "Cargue el torque máximo de la cabilla."], "motor_nodal.py → PozoNodal.torque(), calibrar_torque()")


def _ay_pip_pwf(an, sv) -> Ayuda:
    s, par = an.sim_actual, an.pozo.par
    if not s:
        return _sin_datos("PIP y Pwf", an)
    v = [Fila("Caudal de petróleo a RPM actuales", fmt(s["qo_bnpd"], 0), "BNPD", T_CALC, "q bomba → qo"),
         Fila("Pwf (presión de fondo fluyente)", fmt(s["pwf_psi"], 0), "psi", T_CALC, "IPR invertida"),
         Fila("PIP (presión en la succión)", fmt(s["pip_psi"], 0), "psi", T_CALC, "Pwf − ρ·0.4335·(TVD arena − TVD bomba)"),
         _geo(sv, an.id_pozo, "tvd_arena_ft", "TVD de la arena", par.tvd_arena, "ft", 0),
         _geo(sv, an.id_pozo, "tvd_bomba_ft", "TVD de la bomba", par.tvd_bomba, "ft", 0),
         Fila("Presión estática P*", fmt(par.p_est, 0), "psi", T_DATO, "")]
    return Ayuda("PIP y Pwf (estimación indirecta)", "Presión en la succión de la bomba (PIP) y frente a la arena (Pwf). No hay sensor de fondo en estos pozos: se estiman.",
                 "Para las RPM actuales: q_bomba = Fc·cap·RPM → qo de tanque (restando el diluente y convirtiendo con Bo y BSW) → Pwf = IPR⁻¹(qo) → "
                 "PIP = Pwf − gradiente × (TVD arena − TVD bomba). El gradiente usa la densidad de la mezcla petróleo-agua a Tyac.",
                 v, ["Depende de que el IP (Joshi o Cierre), la presión estática y Fc sean correctos: error en cualquiera se traslada a PIP/Pwf.",
                     "Si falta el TVD de la arena se asume igual al de la bomba (Pwf = PIP)."],
                 ["Compare con el registro de nivel o sensor (ver validación).", "Cargue el TVD de la arena."], "motor_nodal.py → PozoNodal.simular()")


def _ay_fc(an, sv) -> Ayuda:
    fc, par = an.fc, an.pozo.par
    v = [Fila("Fc de la bomba", fmt(fc.fc, 3), "", T_CALC, fc.ruta), Fila("Modelo", fc.modelo, "", T_CALC, ""),
         Fila("EAP contra la última prueba", fmt(fc.eap_pct, 1) if fc.eap_pct is not None else "—", "%", T_CALC, "objetivo < 5 %"),
         Fila("Pruebas físicas usadas", str(fc.n_datos), "", T_DATO, "tanque / VOX posteriores a la activación"),
         Fila("Bomba actual", fc.bomba, "", T_DATO, "REPORTE"), Fila("Fecha de activación", str(fc.fecha_activacion), "", T_DATO, "REPORTE"),
         Fila("Fc inicial de bomba nueva", fmt(sv.db.get_config("fc_bomba_nueva"), 3), "", T_PARAM, "Configuración")]
    for k, val in fc.parametros.items():
        v.append(Fila(f"parámetro {k}", fmt(val, 4), "", T_CALC, "regresión" if fc.ruta.startswith("RUTA_A") else "Ruta B"))
    if fc.ruta.startswith("RUTA_A"):
        como = ("RUTA A — hay pruebas físicas (no estimadas) posteriores a la fecha de activación de la bomba actual y con su mismo desplazamiento. "
                "Fc_i = q_obs/(cap·RPM), con q_obs = qo·Bo + qw + qdil(si fondo). Regresión no lineal (scipy.optimize.least_squares) sobre el error relativo "
                "con tres modelos: última prueba, constante y desgaste exponencial Fc₀·exp(−k·t). Debe reproducir la ÚLTIMA prueba con EAP < 5 %; entre los que "
                "cumplen se elige el de menor EAP de la serie (el exponencial solo si mejora ≥ 20 %). No se proyecta más de 90 días tras la última prueba.")
    else:
        como = ("RUTA B — la bomba no tiene prueba física posterior a su instalación. Se usa la producción estimada del REPORTE (PBA ACTUAL BNPD) convertida a caudal de "
                "bomba: Fc = [PBA·(Bo+WOR) + qdil(fondo)]/(cap·RPM) si resulta plausible (0.3–1.0); si no, el Fc inicial de bomba nueva. "
                "Las pruebas históricas se descartan porque corresponden a otra bomba (cruce temporal). Marcado: «Bomba recién instalada — pendiente primera prueba física de campo».")
    return Ayuda("Factor de corrección Fc (eficiencia volumétrica de la bomba)", "Fracción del caudal teórico (capacidad × RPM) que la bomba entrega realmente; "
                 "incluye deslizamiento por desgaste del elastómero, gas y pérdidas.", como, v,
                 ["El «%EFIC» del REPORTE equivale a qo_tanque/(cap·RPM): no incluye agua ni diluente, por eso Fc ≥ %EFIC.",
                  "En Ruta B el Fc es una estimación, no una medición."],
                 ["Programe una prueba física de tanque después de instalar la bomba nueva.", "Confirme con quien arma el REPORTE cómo se calcula el «%EFIC»."],
                 "calibracion_fc.py → CalibradorFc.calibrar(), ajustar_modelos(), fc_ruta_b()")


def _ay_qo_actual(an, sv) -> Ayuda:
    s, par = an.sim_actual, an.pozo.par
    if not s:
        return _sin_datos("Qo actual", an)
    v = [Fila("RPM actuales", fmt(par.rpm_actual, 0), "RPM", T_DATO, "REPORTE"), Fila("Capacidad de la bomba", fmt(par.cap_bpd_rpm, 2), "bpd/RPM", T_DATO, "REPORTE / catálogo"),
         Fila("Fc", fmt(s["fc"], 3), "", T_CALC, an.fc.ruta), Fila("Caudal de bomba Fc·cap·RPM", fmt(s["q_bomba_bpd"], 0), "bpd", T_CALC, ""),
         Fila("Diluente que pasa por la bomba", fmt(s["qdil_bpd"], 0), "bpd", T_DATO, "VOX"), Fila("BSW", fmt(par.bsw * 100, 2), "%", T_DATO, "REPORTE"),
         Fila("Bo", fmt(s["bo"], 4), "bbl/STB", T_CALC, "PVT a la PIP"), Fila("Qo de tanque modelado", fmt(s["qo_bnpd"], 0), "BNPD", T_CALC, "")]
    return Ayuda("Qo actual (modelo)", "Caudal de petróleo de tanque que el modelo estima a las RPM actuales.",
                 "qo = (Fc·cap·RPM − qdil)/(Bo + WOR), con WOR = BSW/(1−BSW). Con Ruta B coincide con la PBA del REPORTE (se derivó de ella); con Ruta A es "
                 "independiente y sirve de verificación.", v, ["Se asume que el diluente se inyecta al fondo y pasa por la bomba."],
                 ["Compare con la última prueba de tanque."], "motor_nodal.py → PozoNodal.simular()")


def _ay_opt(an, sv) -> Ayuda:
    o, par = an.opt, an.pozo.par
    v = [Fila("RPM óptima", fmt(o.rpm_optima, 1), "RPM", T_CALC, ""), Fila("Frecuencia correspondiente", fmt(o.hz_optima, 1), "Hz", T_CALC, "RPM / rpm_por_hz"),
         Fila("Qo óptimo", fmt(o.qo_optimo, 0), "BNPD", T_CALC, ""), Fila("Qo actual (modelo)", fmt(o.qo_actual, 0), "BNPD", T_CALC, ""),
         Fila("Δ Qo", fmt(o.delta_qo, 0), "BNPD", T_CALC, "óptimo − actual"), Fila("PIP mínima del candado", fmt(o.pip_min_usada, 0), "psi", T_PARAM, "Configuración (pip_min_psi)"),
         Fila("Candado limitante", NOMBRES_CANDADO.get(o.limitante, str(o.limitante)), "", T_CALC, ""),
         Fila("RPM por Hz", fmt(sv.db.get_config("rpm_por_hz"), 2), "RPM/Hz", T_PARAM, "VERIFICAR con la caja reductora"),
         Fila("Rango de frecuencia VFD", f"{sv.db.get_config('freq_min_hz'):g}–{sv.db.get_config('freq_max_hz'):g}", "Hz", T_PARAM, "Configuración"),
         Fila("RPM mín–máx de la bomba", f"{par.rpm_min:g}–{par.rpm_max:g}", "RPM", T_DATO, "catálogo / Configuración")]
    estado = {"OPTIMO": "", "SIN_SOLUCION_SEGURA": " NO HAY SOLUCIÓN SEGURA con los candados actuales.", "DATOS_INSUFICIENTES": " Faltan datos."}[o.estado]
    return Ayuda("Optimización de RPM", "RPM del variador que maximizan el caudal de petróleo sin violar los 4 candados." + estado,
                 "Se barre la malla de RPM permitida, se simula el nodal en cada punto (IPR, bomba, VLP) y se evalúan los candados. Como Qo crece con las RPM "
                 "mientras PIP baja y torque/ΔP suben, cada candado fija un tope: se ubica la frontera factible con brentq y se maximiza Qo con "
                 "scipy.optimize.minimize_scalar dentro del intervalo factible. El candado que fija el tope es el «limitante».",
                 v, ["Un candado sin dato queda GRIS y el resultado INCOMPLETO: no aplicar en campo.",
                     "Con P* cercana a la PIP mínima el drawdown permitido es casi nulo y el óptimo seguro puede ser menor que la operación actual."],
                 ["Con PIP mínima = 0 el óptimo llega hasta donde el yacimiento aporta; si el pozo tiene gas libre o espuma, fije una PIP mínima en Configuración (pip_min_psi).", "Cargue ΔP máx. y torque máx."],
                 "optimizador_vfd.py → OptimizadorVFD.optimizar(), buscar()")


def _ay_candado(clave: str):
    def f(an, sv) -> Ayuda:
        o, par = an.opt, an.pozo.par
        act = next((c for c in o.candados_actual if c.clave == clave), None)
        opt = next((c for c in o.candados_optimo if c.clave == clave), None)
        desc = {
            "PIP": ("La presión en la succión no debe bajar de la mínima: por debajo hay gas libre/espuma y riesgo de cavitación y bloqueo por gas.",
                    "PIP = Pwf − gradiente·(TVD arena − TVD bomba), con Pwf de la IPR invertida.", "PIP mínima (pip_min_psi)", T_PARAM),
            "TORQUE": ("El torque superficial no debe superar el máximo de la sarta de cabillas (y de la bomba si está cargado).",
                       "T = ΔP·Vrev/(2πη) + k·T_viscoso (ver «Torque»).", "Torque máx. de cabilla/bomba", T_DATO),
            "DELTA_P": ("El ΔP de la bomba no debe superar el máximo del estator del catálogo: protege el elastómero.",
                        "ΔP = Pdescarga (VLP) − PIP.", "ΔP máx. del estator (catálogo)", T_DATO),
            "FRECUENCIA": ("La frecuencia del variador debe estar entre 15 y 60 Hz.", "Hz = RPM / rpm_por_hz (≈ 5.83 RPM por Hz).", "Rango de Hz", T_PARAM)}[clave]
        v = []
        for nom, c in (("Operación ACTUAL", act), ("Punto ÓPTIMO", opt)):
            if c is not None:
                v.append(Fila(f"{nom}: valor", fmt(c.valor, 1), c.unidad, T_CALC, c.semaforo.upper()))
        if act is not None:
            v.append(Fila(f"Límite ({desc[2]})", fmt(act.limite, 1) if act.evaluado else "NO CARGADO", act.unidad, desc[3] if act.evaluado else T_ASUM, act.nota))
        return Ayuda(NOMBRES_CANDADO[clave], desc[0], desc[1] + "\nSemáforo: VERDE cumple · ROJO viola · GRIS no evaluable (falta el límite).", v,
                     ["Un candado gris significa que NO se verificó esa condición."], ["Verifique el límite con el fabricante o el diseño de la sarta."],
                     "optimizador_vfd.py → OptimizadorVFD.evaluar_candados()")
    return f


def _ay_escenarios(an, sv) -> Ayuda:
    ref = an.opt.referencia_pwf_empresa
    v = [Fila("Pwf óptima de la empresa", fmt(an.pozo.par.pwf_optima_empresa, 0), "psi", T_DATO, "REPORTE / Cierre")]
    if ref and "rpm" in ref:
        v += [Fila("RPM que dan esa Pwf", fmt(ref["rpm"], 0), "RPM", T_CALC, ""), Fila("Qo resultante", fmt(ref["qo"], 0), "BNPD", T_CALC, ""),
              Fila("Candados que violaría", ", ".join(ref["candados_violados"]) or "ninguno", "", T_CALC, "")]
    return Ayuda("Escenarios de sensibilidad", "Muestra qué pasaría si la PIP mínima fuera menor, y qué operación daría la Pwf óptima que usa la empresa.",
                 "Se repite la optimización con PIP mínima = 400, 300, 200, 100, 0 psi y se calcula la RPM que lleva la Pwf a la óptima de la empresa, indicando "
                 "qué candados violaría. Muestra cuánto Qo se gana (o se arriesga) al exigir una PIP mínima.", v,
                 ["Una PIP mínima alta (≥400 psi) deja casi nada de drawdown cuando P* ≈ 430–550 psi; la Pwf óptima de la empresa es 200–300 psi."],
                 ["Decide which criterion prevails."], "optimizador_vfd.py → barrido_pip_min(), _referencia_pwf()")


def _ay_validacion(an, sv) -> Ayuda:
    v = []
    for m in an.opt.advertencias:
        if m.startswith("Validación"):
            v.append(Fila("PIP modelada vs REPORTE", m, "", T_CALC, ""))
    if an.sensor and an.sensor.get("disponible"):
        v += [Fila("Registros de sensor", str(an.sensor["n"]), "", T_DATO, "Historial data sensor"),
              Fila("EAP de PIP", fmt(an.sensor["eap_pip_pct"], 1), "%", T_CALC, ""), Fila("EAP de Pdescarga", fmt(an.sensor["eap_pd_pct"], 1), "%", T_CALC, "")]
    return Ayuda("Validación cruzada", "Compara la PIP y la presión de descarga calculadas con las medidas (sensor de fondo o registro de nivel).",
                 "Cruce temporal: solo se usan registros cuya bomba es conocida; los anteriores a la bomba actual usan la bomba anterior inferida (confianza baja) y el Fc "
                 "medio de sus pruebas. La presión estática y Pwh usadas son las actuales.", v,
                 ["Registros de 2024 pueden corresponder a otra profundidad de bomba: el resultado es indicativo."],
                 ["Si el error es grande revise IP, presión estática, Fc, diámetros y la lectura de nivel."], "calibracion_fc.py → validar_contra_sensor()")


def _ay_bitacora(an, sv) -> Ayuda:
    return Ayuda("Bitácora técnica", "Registro cronológico de cada decisión y aviso del programa (qué PVT se usó, por qué, qué se asumió).",
                 "Cada módulo escribe con nivel INFO, DECISION, AVISO, ALERTA o ERROR. Se guarda en la base de datos (tabla bitacora) y se puede exportar a .txt para "
                 "anexar al informe.", [], [], ["Revise las líneas ALERTA y AVISO antes de usar los resultados."], "auditoria_log.py")


def _ay_config(an, sv) -> Ayuda:
    v = [Fila(k, fmt(sv.db.get_config(k), 3), "", T_PARAM, d) for k, (_, d) in list(CONFIG_DEFECTO.items())[:6]]
    return Ayuda("Configuración", "Parámetros editables del programa: política operacional y constantes físicas ajustables del modelo.",
                 "Cada parámetro tiene un valor por defecto que se puede cambiar; se guarda en la tabla config y se aplica en el siguiente análisis.", v, [],
                 ["Los parámetros marcados como «SIN VERIFICAR» (p. ej. φ100 de Pal & Rhodes) deberían validarse con datos."], "base_datos.py → CONFIG_DEFECTO · motor_nodal.py → CONFIG_NODAL")


def _ay_campo(spec_txt: str) -> Ayuda:
    ent, campo = spec_txt.split(".", 1)
    c: CampoSpec = ENTIDADES[ent].campo(campo)
    v = [Fila("Unidad", c.unidad or "—", "", T_CONST, ""), Fila("Formato", c.formato, "", T_CONST, ""), Fila("Ejemplo", c.ejemplo or "—", c.unidad, T_CONST, ""),
         Fila("Requerimiento", c.requerido, "", T_CONST, ""), Fila("Alimenta al módulo", c.modulo or "—", "", T_CONST, "")]
    if c.defecto is not None:
        v.append(Fila("Valor por defecto si se deja vacío", str(c.defecto), c.unidad, T_ASUM, ""))
    cons = CONSECUENCIA_FALTANTE.get(c.clave)
    return Ayuda(c.etiqueta, c.ayuda or c.etiqueta, "Se escribe tal como aparece en su fuente; el programa acepta formato venezolano (2,83 → 2.83; 1.371 → 1371 en profundidades y permeabilidades).",
                 v, [f"Si falta: {cons}"] if cons else [], ["Verifique que la unidad coincida con la de su fuente."], "base_datos.py → ENTIDADES")


def _ay_nodal_grafico(an, sv) -> Ayuda:
    par, ipr = an.pozo.par, an.pozo.ipr
    return Ayuda("Gráfico nodal: oferta vs demanda",
                 "Es el «punto de encuentro» entre lo que el yacimiento entrega y lo que el sistema pide. Se dibuja en la succión de la bomba: "
                 "la curva azul (OFERTA) es la presión que le queda a la bomba en la succión para cada caudal; la roja (DEMANDA) es la presión que "
                 "la bomba tiene que vencer en la descarga. La distancia vertical entre las dos, al caudal de operación, es el ΔP que hace la bomba.",
                 "Oferta: se toma cada caudal Qo, la IPR da la presión de fondo Pwf y se resta la columna de fluido hasta la bomba (= PIP). "
                 "Demanda: para el mismo Qo se calcula la presión de descarga (cabezal + fricción en el anular + hidrostática). "
                 "Límite: PIP mínima que permite que la bomba no pase su ΔP máximo (si ese dato está cargado). "
                 "Con «Pwf (fondo)» las curvas se desplazan a la profundidad de la arena.",
                 [Fila("IPR", f"J = {fmt(ipr.j, 2)}", "bpd/psi", T_CALC, ipr.fuente), Fila("P*", fmt(par.p_est, 0), "psi", T_DATO, "REPORTE / Cierre"),
                  Fila("Pwh", fmt(par.pwh, 0), "psi", T_DATO, "REPORTE")],
                 ["El deslizante «¿Y si la bomba gira a…?» recalcula un solo punto con el mismo modelo: la Fc se mantiene constante y el torque con RPM distintas es una extrapolación no verificada."],
                 ["Compare el punto «Actual» con el sensor de fondo si existe; use la lupa/guardar de la barra de debajo para exportar la imagen."],
                 "analisis_extra.py → curvas_nodales(), dibujar_nodal()")


def _ay_sensibilidad(an, sv) -> Ayuda:
    return Ayuda("Sensibilidad de variables operables",
                 "Responde: si cambio en campo esta variable un 10 %, ¿cuánto cambia el Qo? Solo se incluyen cosas que se pueden modificar sin una intervención de yacimiento: "
                 "variador (RPM, frecuencia máxima, relación RPM/Hz), bomba (desplazamiento, Fc por desgaste, ΔP y torque máximos), cabezal y diluente.",
                 "Se mueve cada variable ±10 % dejando las demás fijas y se miden dos cosas: (A) Qo a las condiciones actuales y (B) Qo máximo seguro tras volver a "
                 "optimizar las RPM con los candados. Se ordena por (B). Un efecto 0 significa que esa variable no toca el candado que hoy limita el Qo "
                 "(p. ej. si limita el torque, subir la frecuencia máxima no sirve).",
                 [], ["±10 % es arbitrario: cambia el orden si una variable solo puede variar poco en la práctica.",
                      "Los efectos que pasan por torque heredan la suposición de cómo escala el torque con las RPM."],
                 ["Verifique con el ingeniero de campo cuáles variables realmente se pueden cambiar en ese pozo."],
                 "analisis_extra.py → sensibilidad(), ranking_global()")


_AYUDAS: Dict[str, Callable[[Analisis, "Servicios"], Ayuda]] = {
    "nodal_grafico": _ay_nodal_grafico, "sensibilidad": _ay_sensibilidad,
    "guia_general": _ay_guia, "pvt_origen": _ay_pvt_origen, "pvt_pb": _ay_pvt_pb, "pvt_visc": _ay_pvt_visc, "pvt_mezcla": _ay_pvt_mezcla,
    "ipr": _ay_ipr, "vlp": _ay_vlp, "dp_bomba": _ay_dp, "torque": _ay_torque, "pip_pwf": _ay_pip_pwf, "fc": _ay_fc, "qo_actual": _ay_qo_actual,
    "opt": _ay_opt, "escenarios": _ay_escenarios, "validacion": _ay_validacion, "bitacora": _ay_bitacora, "config": _ay_config,
    "cand_PIP": _ay_candado("PIP"), "cand_TORQUE": _ay_candado("TORQUE"), "cand_DELTA_P": _ay_candado("DELTA_P"), "cand_FRECUENCIA": _ay_candado("FRECUENCIA"),
}
_AYUDAS_SIN_POZO = {"guia_general", "bitacora", "config"}


def construir_ayuda(clave: str, an: Optional[Analisis], sv: Servicios) -> Ayuda:
    """Contenido del botón «?» para un resultado (usa los valores REALES del último análisis)."""
    if clave.startswith("campo:"):
        return _ay_campo(clave[6:])
    f = _AYUDAS.get(clave)
    if f is None:
        return Ayuda(clave, "Sin descripción.", "")
    if clave not in _AYUDAS_SIN_POZO and (an is None or an.estado != "OK" or an.pozo is None):
        return _sin_datos(clave, an)
    try:
        return f(an, sv)
    except Exception as e:                                   # la ayuda nunca debe tumbar la aplicación
        return Ayuda(clave, "No se pudo generar la explicación de este resultado.", f"{type(e).__name__}: {e}")


# =====================================================================================
# 3. COMPONENTES GRÁFICOS REUTILIZABLES
# =====================================================================================
class BotonAyuda(ctk.CTkButton):
    """Botón redondo «?» que abre la explicación del resultado (de dónde salió, qué valores usó…)."""

    def __init__(self, master, app: "App", clave: str, **kw):
        super().__init__(master, text="?", width=24, height=24, corner_radius=12, fg_color=COLOR["info"], hover_color="#0d47a1",
                         text_color="white", font=ctk.CTkFont(size=13, weight="bold"), command=lambda: app.abrir_ayuda(clave), **kw)


class VentanaAyuda(ctk.CTkToplevel):
    """Ventana con la trazabilidad completa de un resultado."""

    def __init__(self, app: "App", ay: Ayuda):
        super().__init__(app)
        self.ay = ay
        self.title(f"¿De dónde sale? — {ay.titulo}")
        self.geometry("900x740")
        try:
            self.transient(app)
        except Exception:
            pass
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        caja = ctk.CTkTextbox(self, wrap="word", font=ctk.CTkFont(size=13))
        caja.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 4))
        caja.tag_config("titulo", foreground=COLOR["texto"])
        caja.tag_config("seccion", foreground=COLOR["info"])
        caja.tag_config("nota", foreground=COLOR["gris"])
        for t, col in COLOR_TIPO.items():
            caja.tag_config("t_" + t, foreground=col)

        def w(txt, *tags):
            caja.insert("end", txt, tags)

        w(ay.titulo + "\n", "titulo")
        w("\n¿QUÉ ES?\n", "seccion")
        w(ay.que_es + "\n")
        w("\n¿DE DÓNDE SALE / CÓMO SE CALCULA?\n", "seccion")
        w(ay.como_sale + "\n")
        if ay.valores:
            w("\nVALORES QUE USÓ  (etiqueta de color = tipo de valor)\n", "seccion")
            for f in ay.valores:
                w(f"  ● {f.tipo:<10} ", "t_" + f.tipo)
                w(f"{f.nombre}: ")
                w(f"{f.valor} {f.unidad}".strip(), "titulo")
                if f.origen:
                    w(f"   ({f.origen})", "nota")
                w("\n")
            w("\nSignificado de las etiquetas:\n", "nota")
            usados = {f.tipo for f in ay.valores}
            for t in (T_DATO, T_CONST, T_PARAM, T_ASUM, T_CALC):
                if t in usados:
                    w(f"  {t}: ", "t_" + t)
                    w(LEYENDA_TIPOS[t] + "\n", "nota")
        if ay.supuestos:
            w("\nSUPUESTOS Y LÍMITES\n", "seccion")
            for s in ay.supuestos:
                w(f"  ▲ {s}\n")
        if ay.verificar:
            w("\nQUÉ DEBE VERIFICAR\n", "seccion")
            for s in ay.verificar:
                w(f"  ☐ {s}\n")
        if ay.donde:
            w(f"\nCódigo fuente: {ay.donde}\n", "nota")
        caja.configure(state="disabled")
        fila = ctk.CTkFrame(self, fg_color="transparent")
        fila.grid(row=1, column=0, sticky="e", padx=10, pady=(0, 10))
        ctk.CTkButton(fila, text="Copiar texto", width=120, command=self._copiar).pack(side="left", padx=4)
        ctk.CTkButton(fila, text="Cerrar", width=100, fg_color=COLOR["gris"], hover_color="#424242", command=self.destroy).pack(side="left", padx=4)

    def _copiar(self):
        self.clipboard_clear()
        self.clipboard_append(ayuda_a_texto(self.ay))


class Tarjeta(ctk.CTkFrame):
    """Indicador con título, valor grande, subtítulo, nota de datos asumidos y botón «?»."""

    def __init__(self, master, app: "App", titulo: str, clave_ayuda: Optional[str] = None, ancho: int = 210):
        super().__init__(master, fg_color=COLOR["tarjeta"], border_width=1, border_color=COLOR["borde"], corner_radius=8)
        self.ancho = ancho
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text=titulo, font=ctk.CTkFont(size=12, weight="bold"), text_color=COLOR["gris"], anchor="w",
                     wraplength=ancho - 40, justify="left").grid(row=0, column=0, sticky="w", padx=(10, 2), pady=(8, 0))
        if clave_ayuda:
            BotonAyuda(self, app, clave_ayuda).grid(row=0, column=1, padx=(0, 8), pady=(6, 0), sticky="e")
        self.valor = ctk.CTkLabel(self, text="—", font=ctk.CTkFont(size=21, weight="bold"), text_color=COLOR["texto"], anchor="w",
                                  wraplength=ancho - 16, justify="left")
        self.valor.grid(row=1, column=0, columnspan=2, sticky="w", padx=10)
        self.sub = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=11), text_color=COLOR["gris"], anchor="w", wraplength=ancho - 16, justify="left")
        self.sub.grid(row=2, column=0, columnspan=2, sticky="w", padx=10)
        self.nota = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=10), text_color=COLOR["aviso"], anchor="w", wraplength=ancho - 16, justify="left")
        self.nota.grid(row=3, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 8))

    def poner(self, valor: str, sub: str = "", color: Optional[str] = None, nota: str = ""):
        self.valor.configure(text=valor, text_color=color or COLOR["texto"])
        self.sub.configure(text=sub)
        self.nota.configure(text=nota)


class TablaTree(ctk.CTkFrame):
    """Tabla con barras de desplazamiento (ttk.Treeview) que se llena desde un DataFrame."""

    def __init__(self, master, columnas: List[str], anchos: Optional[Dict[str, int]] = None, altura: int = 8):
        super().__init__(master, fg_color="transparent")
        self.columnas = columnas
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(self, columns=columnas, show="headings", height=altura)
        sy = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        sx = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        for c in columnas:
            self.tree.heading(c, text=c.replace("_", " "))
            self.tree.column(c, width=(anchos or {}).get(c, 100), anchor="center", stretch=True)
        self.tree.tag_configure("rojo", background=COLOR["falta_bg"])
        self.tree.tag_configure("verde", background=COLOR["ok_bg"])
        self.tree.tag_configure("ambar", background=COLOR["asumido_bg"])

    def limpiar(self):
        self.tree.delete(*self.tree.get_children())

    def llenar(self, df: Optional[pd.DataFrame], tag_fn: Optional[Callable[[pd.Series], str]] = None, nd: int = 2):
        self.limpiar()
        if df is None or len(df) == 0:
            return
        for _, r in df.iterrows():
            vals = []
            for c in self.columnas:
                v = r.get(c, "")
                if isinstance(v, (float, np.floating)):
                    v = "—" if not np.isfinite(v) else f"{v:.{nd}f}"
                elif isinstance(v, pd.Timestamp):
                    v = v.strftime("%Y-%m-%d")
                elif v is None or (isinstance(v, float) and np.isnan(v)):
                    v = "—"
                vals.append(str(v))
            self.tree.insert("", "end", values=vals, tags=((tag_fn(r),) if tag_fn else ()))


class Grafico(ctk.CTkFrame):
    """Figura de Matplotlib incrustada, con barra de herramientas (zoom, mover, guardar imagen)."""

    def __init__(self, master, ancho: float = 5.4, alto: float = 3.5, barra: bool = True):
        super().__init__(master, fg_color=COLOR["tarjeta"], border_width=1, border_color=COLOR["borde"], corner_radius=8)
        self.fig = Figure(figsize=(ancho, alto), dpi=100, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.barra = None
        if barra:                                   # lupa, mover, volver, y GUARDAR como PNG/PDF/SVG
            marco = tk.Frame(self, bg="white")
            marco.pack(side="bottom", fill="x")
            try:
                self.barra = NavigationToolbar2Tk(self.canvas, marco, pack_toolbar=False)
                self.barra.update()
                self.barra.pack(side="left")
            except Exception:
                self.barra = None
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

    def dibujar(self):
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()


class PanelNotas(ctk.CTkScrollableFrame):
    """Lista de «Notas del analista»: lo que falta, lo que se asumió y lo que conviene verificar."""

    def __init__(self, master, altura: int = 200):
        super().__init__(master, fg_color=COLOR["fondo"], height=altura, corner_radius=8)
        self.grid_columnconfigure(0, weight=1)

    def mostrar(self, comentarios: List[Comentario], vacio: str = "Sin notas: todos los datos necesarios están cargados."):
        for w in self.winfo_children():
            w.destroy()
        if not comentarios:
            ctk.CTkLabel(self, text=vacio, text_color=COLOR["ok"], anchor="w").grid(row=0, column=0, sticky="w", padx=8, pady=6)
            return
        for i, c in enumerate(comentarios):
            fila = ctk.CTkFrame(self, fg_color=FONDO_NOTA[c.nivel], corner_radius=6)
            fila.grid(row=i, column=0, sticky="ew", padx=4, pady=2)
            fila.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(fila, text=f"{ICONO_NOTA[c.nivel]} {c.nivel}", width=88, anchor="w", text_color=COLOR_NOTA[c.nivel],
                         font=ctk.CTkFont(size=11, weight="bold")).grid(row=0, column=0, padx=(8, 4), pady=4, sticky="nw")
            ctk.CTkLabel(fila, text=c.texto, anchor="w", justify="left", wraplength=900, text_color=COLOR["texto"],
                         font=ctk.CTkFont(size=12)).grid(row=0, column=1, sticky="w", padx=2, pady=4)
            ctk.CTkLabel(fila, text=c.modulo, anchor="e", text_color=COLOR["gris"], font=ctk.CTkFont(size=10)).grid(row=0, column=2, padx=8)


class BannerNotas(ctk.CTkFrame):
    """Franja compacta con las notas del analista de un módulo, visible en la parte superior de cada pestaña."""

    def __init__(self, master, app: "App", modulos: Tuple[str, ...], maximo: int = 3):
        super().__init__(master, fg_color=COLOR["asumido_bg"], corner_radius=8)
        self.app, self.modulos, self.maximo = app, modulos, maximo
        self.grid_columnconfigure(0, weight=1)
        self.texto = ctk.CTkLabel(self, text="", anchor="w", justify="left", wraplength=1180, text_color=COLOR["texto"], font=ctk.CTkFont(size=12))
        self.texto.grid(row=0, column=0, sticky="w", padx=10, pady=6)
        ctk.CTkButton(self, text="Ver todas las notas", width=130, height=24, fg_color=COLOR["aviso"], hover_color="#e65100",
                      command=lambda: app.tabs.set("Resumen")).grid(row=0, column=1, padx=8)

    def mostrar(self, an: Optional[Analisis]):
        notas = an.notas(*self.modulos) if an else []
        notas = [n for n in notas if n.nivel != "INFO"] or notas
        if not notas:
            self.configure(fg_color=COLOR["ok_bg"])
            self.texto.configure(text="✔ Sin datos faltantes ni supuestos en este módulo.")
            return
        grave = any(n.nivel in ("FALTA", "ALERTA") for n in notas)
        self.configure(fg_color=COLOR["falta_bg"] if grave else COLOR["asumido_bg"])
        lineas = [f"{ICONO_NOTA[n.nivel]} {n.texto}" for n in notas[: self.maximo]]
        if len(notas) > self.maximo:
            lineas.append(f"… y {len(notas) - self.maximo} nota(s) más.")
        self.texto.configure(text="NOTAS DEL ANALISTA\n" + "\n".join(lineas))


# =====================================================================================
# 3b. FORMULARIOS DE DATOS MANUALES (con ejemplo, unidad y verificación de lo transcrito)
# =====================================================================================
class Formulario(ctk.CTkScrollableFrame):
    """
    Un renglón por campo: etiqueta · valor (con ejemplo) · unidad · «se interpretó como…» · estado/comentario · «?».
    El comentario indica si el dato está cargado, si falta, o qué valor usará el programa en su lugar.
    """

    def __init__(self, master, app: "App", entidad: str):
        super().__init__(master, fg_color=COLOR["fondo"])
        self.app, self.entidad, self.spec = app, entidad, ENTIDADES[entidad]
        self.w: Dict[str, Any] = {}
        self.eco: Dict[str, Any] = {}
        self.est: Dict[str, Any] = {}
        self.grid_columnconfigure(4, weight=1)
        for j, h in enumerate(["Campo", "Valor  (Ej: …)", "Unidad", "Se interpretó como", "Estado / comentario", ""]):
            ctk.CTkLabel(self, text=h, font=ctk.CTkFont(size=11, weight="bold"), text_color=COLOR["gris"], anchor="w").grid(
                row=0, column=j, sticky="w", padx=4, pady=(2, 6))
        for i, c in enumerate(self.spec.campos, start=1):
            col = COLOR["mal"] if c.requerido == "OBLIGATORIO" else COLOR["aviso"] if c.requerido == "RECOMENDADO" else COLOR["gris"]
            ctk.CTkLabel(self, text=("* " if c.requerido == "OBLIGATORIO" else "") + c.etiqueta, anchor="w", justify="left", wraplength=250,
                         text_color=col, font=ctk.CTkFont(size=12, weight="bold" if c.requerido == "OBLIGATORIO" else "normal")
                         ).grid(row=i, column=0, sticky="w", padx=4, pady=3)
            if c.tipo == "opcion":
                wd = ctk.CTkOptionMenu(self, values=[""] + list(c.opciones), width=190, command=lambda v, k=c.clave: self._al_cambiar(k))
                wd.set("")
            else:
                wd = ctk.CTkEntry(self, width=190, placeholder_text=f"Ej: {c.ejemplo}" if c.ejemplo else "")
                wd.bind("<KeyRelease>", lambda e, k=c.clave: self._al_cambiar(k))
            wd.grid(row=i, column=1, padx=4, pady=3, sticky="w")
            self.w[c.clave] = wd
            ctk.CTkLabel(self, text=c.unidad or "", width=70, anchor="w", font=ctk.CTkFont(size=12, weight="bold"),
                         text_color=COLOR["info"]).grid(row=i, column=2, padx=4, sticky="w")
            self.eco[c.clave] = ctk.CTkLabel(self, text="", width=150, anchor="w", font=ctk.CTkFont(size=11))
            self.eco[c.clave].grid(row=i, column=3, padx=4, sticky="w")
            self.est[c.clave] = ctk.CTkLabel(self, text="", anchor="w", justify="left", wraplength=470, font=ctk.CTkFont(size=11))
            self.est[c.clave].grid(row=i, column=4, padx=4, sticky="w")
            BotonAyuda(self, app, f"campo:{entidad}.{c.clave}").grid(row=i, column=5, padx=4)
        n = len(self.spec.campos) + 1
        self.msg = ctk.CTkLabel(self, text="", anchor="w", justify="left", wraplength=900, font=ctk.CTkFont(size=12))
        self.msg.grid(row=n, column=0, columnspan=5, sticky="w", padx=4, pady=(10, 2))
        fila = ctk.CTkFrame(self, fg_color="transparent")
        fila.grid(row=n + 1, column=0, columnspan=5, sticky="w", padx=4, pady=4)
        ctk.CTkButton(fila, text="Guardar", width=130, fg_color=COLOR["ok"], hover_color="#1b5e20", command=self.guardar).pack(side="left", padx=4)
        ctk.CTkButton(fila, text="Recargar", width=110, fg_color=COLOR["gris"], hover_color="#424242",
                      command=lambda: self.cargar(self.clave_actual())).pack(side="left", padx=4)
        ctk.CTkButton(fila, text="Limpiar para un registro nuevo", width=210, fg_color=COLOR["gris"], hover_color="#424242",
                      command=self.limpiar).pack(side="left", padx=4)

    # ------------------------------------------------------------------ lectura/escritura de widgets
    def _leer(self, k: str) -> str:
        return str(self.w[k].get()).strip()

    def _escribir(self, k: str, texto: str):
        wd = self.w[k]
        if isinstance(wd, ctk.CTkOptionMenu):
            wd.set(texto)
        else:
            wd.delete(0, "end")
            if texto:
                wd.insert(0, texto)

    def recoger(self) -> Dict[str, str]:
        return {c.clave: self._leer(c.clave) for c in self.spec.campos}

    def clave_actual(self) -> Dict[str, Any]:
        return {k: self._leer(k) or None for k in self.spec.claves}

    def limpiar(self):
        for c in self.spec.campos:
            self._escribir(c.clave, "")
            self.eco[c.clave].configure(text="")
            self.est[c.clave].configure(text="", text_color=COLOR["gris"])
        self.msg.configure(text="Formulario vacío: escriba los datos del nuevo registro.", text_color=COLOR["info"])

    # --------------------------------------------------------------------------------- eco
    def _al_cambiar(self, k: str):
        c = self.spec.campo(k)
        txt = self._leer(k)
        lbl = self.eco[k]
        if txt == "":
            lbl.configure(text="")
            return
        limpio, errores = self.app.sv.db.validar(self.entidad, {k: txt})
        err = [e for e in errores if e.startswith(c.etiqueta + ":")]
        if err or limpio.get(k) is None:
            lbl.configure(text="✖ " + (err[0].split(":", 1)[1].strip()[:60] if err else "no válido"), text_color=COLOR["mal"])
        else:
            v = limpio[k]
            lbl.configure(text=f"→ {v:g} {c.unidad}".strip() if isinstance(v, float) else f"→ {v}", text_color=COLOR["ok"])

    # ----------------------------------------------------------------------------- estado
    def _estado(self, c: CampoSpec, guardado: Optional[Dict[str, Any]], con_def: Optional[Dict[str, Any]]) -> Tuple[str, str]:
        if guardado and guardado.get(c.clave) is not None:
            return f"✔ Cargado ({guardado.get('origen', '?')}, {str(guardado.get('actualizado', ''))[:10]})", COLOR["ok"]
        cons = CONSECUENCIA_FALTANTE.get(c.clave)
        if c.defecto is not None or (con_def and con_def.get(c.clave) is not None and c.clave in con_def.get("_defectos_usados", [])):
            val = (con_def or {}).get(c.clave, c.defecto)
            return f"▲ Vacío: el programa usa el valor por defecto {val} {c.unidad}".strip(), COLOR["aviso"]
        if c.requerido == "OBLIGATORIO":
            return "✖ FALTA — obligatorio para " + (c.modulo or "el cálculo") + ". " + (cons or ""), COLOR["mal"]
        if c.requerido == "RECOMENDADO":
            return "▲ No especificado (recomendado). " + (cons or ""), COLOR["aviso"]
        return "Opcional" + (f". {cons}" if cons else ""), COLOR["gris"]

    def cargar(self, clave: Dict[str, Any]):
        """Carga un registro existente (o vacío) y pinta el estado de cada campo."""
        guardado = con_def = None
        if all(clave.get(k) for k in self.spec.claves):
            guardado, con_def = self.app.sv.estado_manual(self.entidad, {k: clave[k] for k in self.spec.claves})
        for c in self.spec.campos:
            v = (guardado or {}).get(c.clave)
            if v is None and c.clave in self.spec.claves:
                v = clave.get(c.clave)
            self._escribir(c.clave, "" if v is None else (f"{v:g}" if isinstance(v, float) else str(v)))
            self._al_cambiar(c.clave)
            if c.clave in self.spec.claves and not guardado:
                self.est[c.clave].configure(text="", text_color=COLOR["gris"])
                continue
            txt, col = self._estado(c, guardado, con_def)
            self.est[c.clave].configure(text=txt, text_color=col)
        obl = [c.etiqueta for c in self.spec.campos if c.requerido == "OBLIGATORIO" and c.clave not in self.spec.claves
               and (guardado is None or guardado.get(c.clave) is None)]
        if guardado is None and all(clave.get(k) for k in self.spec.claves):
            self.msg.configure(text="Registro nuevo: aún no hay datos guardados para esta clave.", text_color=COLOR["aviso"])
        elif obl:
            self.msg.configure(text=f"Faltan {len(obl)} campo(s) obligatorio(s): " + "; ".join(obl[:6]) + ("…" if len(obl) > 6 else ""), text_color=COLOR["mal"])
        else:
            self.msg.configure(text="✔ Todos los campos obligatorios están cargados.", text_color=COLOR["ok"])

    def guardar(self):
        ok, errores = self.app.sv.db.guardar_manual(self.entidad, self.recoger())
        clave = self.clave_actual()
        if errores:
            self.msg.configure(text="Se guardó lo válido; revise:\n• " + "\n• ".join(errores), text_color=COLOR["mal"])
        else:
            self.msg.configure(text="✔ Guardado. Recalculando el pozo…", text_color=COLOR["ok"])
        if all(clave.values()):
            self.cargar(clave)
            if errores:
                self.msg.configure(text="Se guardó lo válido; revise:\n• " + "\n• ".join(errores), text_color=COLOR["mal"])
        self.app.despues_de_guardar(self.entidad, clave)


# =====================================================================================
# 4. APLICACIÓN PRINCIPAL
# =====================================================================================
COLOR_NIVEL_LOG = {"INFO": "#37474f", "DECISION": "#1565c0", "AVISO": "#ef6c00", "ALERTA": "#c62828", "ERROR": "#b71c1c"}
SEMAFORO = {"verde": ("#2e7d32", "● CUMPLE"), "rojo": ("#c62828", "● VIOLA"), "gris": ("#9e9e9e", "● SIN EVALUAR")}



class Contexto:
    """Lo que recibe un trabajo en segundo plano para avisar a la ventana de progreso (seguro entre hilos)."""

    def __init__(self, cola: "queue.Queue", flag: threading.Event):
        self._cola, self._flag = cola, flag

    def progreso(self, i: float, n: float, texto: str = ""):
        self._cola.put(("prog", (i, n, texto)))

    def fila(self, datos: Dict[str, Any]):
        self._cola.put(("fila", datos))

    def log(self, texto: str):
        self._cola.put(("log", texto))

    def cancelado(self) -> bool:
        return self._flag.is_set()


class VentanaProgreso(ctk.CTkToplevel):
    """Ventana «Calculando…» (estilo PROSPER): paso actual, barra, tabla de resultados en vivo y registro de cálculos en tiempo real."""

    def __init__(self, app: "App", titulo: str, columnas: Optional[List[str]] = None, anchos: Optional[Dict[str, int]] = None):
        super().__init__(app)
        self.title(titulo)
        self.geometry("860x580")
        self.minsize(640, 420)
        try:
            self.transient(app)
        except Exception:
            pass
        self.flag = threading.Event()
        self.columnas = columnas
        self._indet = True
        self.protocol("WM_DELETE_WINDOW", self._pedir_cancelar)
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text=titulo, font=ctk.CTkFont(size=17, weight="bold"), text_color=COLOR["info"]).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 0))
        self.lbl = ctk.CTkLabel(self, text="Preparando…", anchor="w")
        self.lbl.grid(row=1, column=0, sticky="ew", padx=14)
        self.barra = ctk.CTkProgressBar(self, mode="indeterminate")
        self.barra.grid(row=2, column=0, sticky="ew", padx=14, pady=6)
        self.barra.start()
        fila_tabla = 3
        if columnas:
            self.grid_rowconfigure(3, weight=1)
            self.tabla = TablaTree(self, columnas, anchos, altura=6)
            self.tabla.grid(row=3, column=0, sticky="nsew", padx=14, pady=4)
            fila_tabla = 4
        else:
            self.tabla = None
        ctk.CTkLabel(self, text="Cálculos en tiempo real:", anchor="w", font=ctk.CTkFont(weight="bold")).grid(row=fila_tabla, column=0, sticky="w", padx=14)
        self.grid_rowconfigure(fila_tabla + 1, weight=1)
        self.txt = ctk.CTkTextbox(self, height=170, font=("Consolas", 10))
        self.txt.grid(row=fila_tabla + 1, column=0, sticky="nsew", padx=14, pady=4)
        self.txt.configure(state="disabled")
        pie = ctk.CTkFrame(self, fg_color="transparent")
        pie.grid(row=fila_tabla + 2, column=0, sticky="ew", padx=14, pady=(2, 10))
        self.lbl_nota = ctk.CTkLabel(pie, text="Espere a que termine; el programa sigue trabajando aunque la ventana parezca quieta.", text_color=COLOR["gris"])
        self.lbl_nota.pack(side="left")
        self.btn = ctk.CTkButton(pie, text="Cancelar", width=110, fg_color=COLOR["mal"], hover_color="#8e0000", command=self._pedir_cancelar)
        self.btn.pack(side="right")
        self.after(200, self._tomar_foco)

    def _tomar_foco(self):
        try:
            self.lift()
            self.grab_set()                          # bloquea los clics en la ventana principal mientras se calcula
        except Exception:
            pass

    def _pedir_cancelar(self):
        if not self.flag.is_set():
            self.flag.set()
            self.lbl_nota.configure(text="Cancelando… termina el pozo/paso en curso y se detiene.", text_color=COLOR["aviso"])
            self.btn.configure(state="disabled")

    def aplicar(self, tipo: str, dato: Any):
        try:
            if tipo == "prog":
                i, n, texto = dato
                if n and n > 0:
                    if self._indet:
                        self.barra.stop()
                        self.barra.configure(mode="determinate")
                        self._indet = False
                    self.barra.set(max(0.0, min(1.0, i / n)))
                    self.lbl.configure(text=f"{texto}   [{int(i)} de {int(n)}]" if n > 1 else texto)
                else:
                    self.lbl.configure(text=texto)
            elif tipo == "fila" and self.tabla is not None:
                self.tabla.tree.insert("", "end", values=[str(dato.get(c, "")) for c in self.columnas])
                self.tabla.tree.yview_moveto(1.0)
            elif tipo == "log":
                self.log(str(dato))
        except Exception:
            pass

    def log(self, texto: str):
        try:
            self.txt.configure(state="normal")
            self.txt.insert("end", texto + "\n")
            n = int(self.txt.index("end-1c").split(".")[0])
            if n > 500:
                self.txt.delete("1.0", f"{n - 500}.0")
            self.txt.see("end")
            self.txt.configure(state="disabled")
        except Exception:
            pass


class VentanaElegirPozos(ctk.CTkToplevel):
    """Casillas para elegir qué pozos recalcular."""

    def __init__(self, app: "App", pozos: List[str], al_aceptar: Callable[[List[str]], None]):
        super().__init__(app)
        self.title("Recalcular pozos…")
        self.geometry("360x460")
        self.transient(app)
        self.al_aceptar = al_aceptar
        self.vars: Dict[str, Any] = {}
        ctk.CTkLabel(self, text="Marque los pozos a recalcular", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=14, pady=(12, 2))
        ctk.CTkLabel(self, text="⚠ = sin calcular o desactualizado", text_color=COLOR["aviso"]).pack(anchor="w", padx=14)
        marco = ctk.CTkScrollableFrame(self)
        marco.pack(fill="both", expand=True, padx=10, pady=6)
        for pz in pozos:
            v = tk.BooleanVar(value=app.sv.desactualizado(pz))
            self.vars[pz] = v
            ctk.CTkCheckBox(marco, text=pz + ("   ⚠" if app.sv.desactualizado(pz) else ""), variable=v).pack(anchor="w", pady=2)
        f = ctk.CTkFrame(self, fg_color="transparent")
        f.pack(fill="x", padx=10, pady=(0, 10))
        ctk.CTkButton(f, text="Todos", width=70, fg_color=COLOR["gris"], command=lambda: [v.set(True) for v in self.vars.values()]).pack(side="left", padx=2)
        ctk.CTkButton(f, text="Ninguno", width=70, fg_color=COLOR["gris"], command=lambda: [v.set(False) for v in self.vars.values()]).pack(side="left", padx=2)
        ctk.CTkButton(f, text="Calcular", width=100, command=self._ok).pack(side="right", padx=2)
        self.after(150, lambda: self._grab())

    def _grab(self):
        try:
            self.grab_set()
        except Exception:
            pass

    def _ok(self):
        ids = [pz for pz, v in self.vars.items() if v.get()]
        self.destroy()
        if ids:
            self.al_aceptar(ids)


class VentanaArchivos(ctk.CTkToplevel):
    """Un botón de carga por archivo de datos, con ✔ cuando ya está cargado. Sirve para «Nuevo análisis» y para añadir/actualizar archivos."""

    def __init__(self, app: "App", titulo: str = "Archivos de datos", nuevo: bool = False):
        super().__init__(app)
        self.app = app
        self.title(titulo)
        self.geometry("820x560")
        self.minsize(700, 420)
        self.transient(app)
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text=titulo, font=ctk.CTkFont(size=18, weight="bold"), text_color=COLOR["info"]).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 0))
        ctk.CTkLabel(self, wraplength=780, justify="left", text_color=COLOR["gris"],
                     text=("Cargue cada archivo con su botón. El programa reconoce las hojas por su contenido, así que un mismo Excel puede traer varias "
                           "(p. ej. el REPORTE trae también la pestaña de pruebas VOX). El ✔ sale de lo que realmente quedó guardado en la base de datos. "
                           "Después de cargar, los cálculos quedan marcados como NO actualizados hasta que presione «Recalcular».")).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 6))
        self.marco = ctk.CTkScrollableFrame(self)
        self.marco.grid(row=2, column=0, sticky="nsew", padx=10, pady=4)
        self.marco.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=1)
        pie = ctk.CTkFrame(self, fg_color="transparent")
        pie.grid(row=3, column=0, sticky="ew", padx=10, pady=(4, 10))
        ctk.CTkButton(pie, text="Exportar plantilla Excel", width=170, fg_color=COLOR["gris"], command=app._exportar_plantilla).pack(side="left", padx=2)
        ctk.CTkButton(pie, text="Cerrar", width=90, fg_color=COLOR["gris"], command=self.destroy).pack(side="right", padx=2)
        ctk.CTkButton(pie, text="Calcular todos los pozos ▶", width=190, fg_color=COLOR["ok"], hover_color="#1b5e20",
                      command=lambda: (self.destroy(), app.recalcular_todos())).pack(side="right", padx=6)
        self.refrescar()

    def refrescar(self):
        for w in self.marco.winfo_children():
            w.destroy()
        for r, e in enumerate(self.app.sv.estado_archivos()):
            ok = e["cargado"]
            ctk.CTkLabel(self.marco, text="✔" if ok else "○", width=34, font=ctk.CTkFont(size=22, weight="bold"),
                         text_color=COLOR["ok"] if ok else COLOR["gris"]).grid(row=r, column=0, padx=6, pady=6)
            f = ctk.CTkFrame(self.marco, fg_color="transparent")
            f.grid(row=r, column=1, sticky="ew", padx=4)
            ctk.CTkLabel(f, text=e["nombre"], anchor="w", font=ctk.CTkFont(weight="bold")).pack(fill="x")
            ctk.CTkLabel(f, text=e["desc"], anchor="w", justify="left", wraplength=470, text_color=COLOR["gris"], font=ctk.CTkFont(size=11)).pack(fill="x")
            ctk.CTkLabel(f, text=("Cargado: " if ok else "Pendiente. ") + e["detalle"], anchor="w", font=ctk.CTkFont(size=11),
                         text_color=COLOR["ok"] if ok else COLOR["aviso"]).pack(fill="x")
            ctk.CTkButton(self.marco, text="Volver a cargar…" if ok else "Cargar…", width=130, fg_color=COLOR["info"] if not ok else COLOR["gris"],
                          command=lambda k=e["clave"]: self.app.cargar_slot(k, self)).grid(row=r, column=2, padx=8)


class App(ctk.CTk):
    def __init__(self, ruta_db: Optional[str] = None):
        super().__init__()
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")
        self.title(APP_TITULO)
        self.geometry("1380x860")
        self.minsize(1100, 700)
        self.configure(fg_color=COLOR["fondo"])
        self.bit = obtener_bitacora()
        self.sv = Servicios(ruta_db, self.bit)
        self.cola: "queue.Queue" = queue.Queue()
        self.cola_log: "queue.Queue" = queue.Queue()
        self.cola_prog: "queue.Queue" = queue.Queue()
        self.ven_prog: Optional[Any] = None
        self.ven_archivos: Optional[Any] = None
        self.ultimo_cancelado = False
        self.ocupado = False
        self.pozo: Optional[str] = None
        self.ayuda_abierta: Optional[Any] = None
        estilo = ttk.Style()
        try:
            estilo.theme_use("clam")
        except Exception:
            pass
        estilo.configure("Treeview", rowheight=24, font=("Segoe UI", 10))
        estilo.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        self._construir_cabecera()
        self.tabs = ctk.CTkTabview(self, fg_color=COLOR["fondo"])
        self.tabs.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        for n in ("Resumen", "Datos", "PVT", "Nodal", "Bomba y Fc", "Optimizador", "Sensibilidad", "Bitácora", "Configuración"):
            self.tabs.add(n)
        self._tab_resumen()
        self._tab_datos()
        self._tab_pvt()
        self._tab_nodal()
        self._tab_fc()
        self._tab_opt()
        self._tab_sens()
        self._tab_bitacora()
        self._tab_config()
        self.estado = ctk.CTkLabel(self, text="Listo.", anchor="w", text_color=COLOR["gris"])
        self.estado.pack(fill="x", padx=12, pady=(0, 4))
        self._construir_banner()
        self._construir_menu()
        self.bind("<Control-r>", lambda e: self.recalcular_pozo())
        self.bit.suscribir(lambda e: self.cola_log.put(e))
        self.after(150, self._sondear)
        self.refrescar_pozos()
        if self.sv.pozos():
            self.estado_txt("Datos cargados. Los cálculos NO se hacen solos (así el programa no se bloquea): "
                            "presione «Recalcular este pozo» o «Recalcular todos».", COLOR["aviso"])
        else:
            self.estado_txt("No hay datos. Menú Archivo ▸ Nuevo análisis para cargar los archivos.", COLOR["aviso"])

    # ------------------------------------------------------------------ cabecera
    def _construir_cabecera(self):
        f = ctk.CTkFrame(self, fg_color=COLOR["tarjeta"], corner_radius=0, border_width=0)
        f.pack(fill="x")
        ctk.CTkLabel(f, text="Optimizador Nodal BCP", font=ctk.CTkFont(size=20, weight="bold"), text_color=COLOR["info"]).pack(side="left", padx=(14, 4), pady=8)
        ctk.CTkLabel(f, text="Extra-heavy oil field · PCP wells", text_color=COLOR["gris"]).pack(side="left", padx=4)
        BotonAyuda(f, self, "guia_general").pack(side="left", padx=8)
        self.combo = ctk.CTkOptionMenu(f, values=["—"], width=150, command=self._al_elegir_pozo)
        self.combo.pack(side="right", padx=10)
        ctk.CTkLabel(f, text="Pozo:", font=ctk.CTkFont(weight="bold")).pack(side="right")
        ctk.CTkButton(f, text="Recalcular todos", width=120, command=self.recalcular_todos).pack(side="right", padx=3)
        ctk.CTkButton(f, text="Recalcular pozos…", width=130, command=self.recalcular_varios).pack(side="right", padx=3)
        ctk.CTkButton(f, text="Recalcular este pozo", width=150, fg_color=COLOR["ok"], hover_color="#1b5e20", command=self.recalcular_pozo).pack(side="right", padx=3)
        ctk.CTkButton(f, text="Archivos de datos…", width=140, fg_color=COLOR["info"], command=self.abrir_archivos).pack(side="right", padx=8)

    # ---------------------------------------------------------------- menú superior
    def _construir_menu(self):
        mb = tk.Menu(self)
        m = tk.Menu(mb, tearoff=0)
        m.add_command(label="Nuevo análisis (desde cero)…", command=self.nuevo_analisis)
        m.add_command(label="Archivos de datos (cargar / actualizar)…", command=self.abrir_archivos)
        sub = tk.Menu(m, tearoff=0)
        for e in self.sv.estado_archivos():
            sub.add_command(label=e["nombre"] + "…", command=lambda k=e["clave"]: self.cargar_slot(k))
        m.add_cascade(label="Cargar un archivo", menu=sub)
        m.add_separator()
        m.add_command(label="Exportar plantilla Excel", command=self._exportar_plantilla)
        m.add_command(label="Generar informe PDF de todos los pozos…", command=self.generar_informe)
        m.add_separator()
        m.add_command(label="Salir", command=self.destroy)
        mb.add_cascade(label="Archivo", menu=m)
        c = tk.Menu(mb, tearoff=0)
        c.add_command(label="Recalcular este pozo   (Ctrl+R)", command=self.recalcular_pozo)
        c.add_command(label="Recalcular pozos…", command=self.recalcular_varios)
        c.add_command(label="Recalcular todos", command=self.recalcular_todos)
        c.add_separator()
        c.add_command(label="Sensibilidad: este pozo", command=self.sens_pozo)
        c.add_command(label="Sensibilidad: todos los pozos", command=self.sens_todos)
        mb.add_cascade(label="Cálculo", menu=c)
        v = tk.Menu(mb, tearoff=0)
        for n in ("Resumen", "Datos", "PVT", "Nodal", "Bomba y Fc", "Optimizador", "Sensibilidad", "Bitácora", "Configuración"):
            v.add_command(label=n, command=lambda n=n: self.tabs.set(n))
        mb.add_cascade(label="Ver", menu=v)
        a = tk.Menu(mb, tearoff=0)
        a.add_command(label="Guía general", command=lambda: self.abrir_ayuda("guia_general"))
        mb.add_cascade(label="Ayuda", menu=a)
        try:
            self.configure(menu=mb)
        except Exception:
            self.tk.call(self._w, "configure", "-menu", mb)
        self.menubar = mb

    # ------------------------------------------------------------ aviso de «no actualizado»
    def _construir_banner(self):
        self.ban_estado = ctk.CTkFrame(self, fg_color="#fff3e0", border_width=1, border_color=COLOR["aviso"], corner_radius=6)
        self.lbl_ban = ctk.CTkLabel(self.ban_estado, text="", text_color="#e65100", anchor="w", justify="left", wraplength=1000,
                                    font=ctk.CTkFont(size=13, weight="bold"))
        self.lbl_ban.pack(side="left", padx=10, pady=5, fill="x", expand=True)
        ctk.CTkButton(self.ban_estado, text="Recalcular todos", width=120, fg_color=COLOR["gris"], command=self.recalcular_todos).pack(side="right", padx=4, pady=4)
        ctk.CTkButton(self.ban_estado, text="Recalcular este pozo", width=150, fg_color=COLOR["aviso"], hover_color="#bf360c",
                      command=self.recalcular_pozo).pack(side="right", padx=4, pady=4)
        self._ban_visible = False

    def _desact(self, pz: str) -> bool:
        an = self.sv.obtener(pz)
        return an is None or an.version != self.sv.version_datos or (an.pip_min != self._pip_min_ui())

    def _pintar_banner(self):
        pz = self.pozo
        msg = ""
        if pz:
            an = self.sv.obtener(pz)
            if an is None:
                msg = f"⚠ {pz} todavía NO está calculado: lo que ve en las pestañas está vacío. Presione «Recalcular este pozo» (Ctrl+R)."
            elif self._desact(pz):
                msg = (f"⚠ Los datos, la configuración o la PIP mínima cambiaron después del último cálculo de {pz} ({an.hora}). "
                       f"Lo que ve NO está actualizado: presione «Recalcular este pozo».")
        if msg:
            self.lbl_ban.configure(text=msg)
            if not self._ban_visible:
                self.ban_estado.pack(fill="x", padx=8, pady=(2, 2), before=self.tabs)
                self._ban_visible = True
        elif self._ban_visible:
            self.ban_estado.pack_forget()
            self._ban_visible = False

    def _etiqueta(self, pz: str) -> str:
        return pz + ("  ⚠" if self._desact(pz) else "")

    def _refrescar_combo(self):
        ids = self.sv.pozos()
        self.combo.configure(values=[self._etiqueta(p) for p in ids] or ["—"])
        self.combo.set(self._etiqueta(self.pozo) if self.pozo else "—")

    def marcar_desactualizado(self, motivo: str):
        """Los cálculos ya no corresponden a los datos: se avisa, NO se recalcula solo (evita bloqueos)."""
        self.sv.datos_cambiaron()
        self._refrescar_combo()
        self._pintar_resumen()
        self._pintar_banner()
        self.estado_txt(f"Cambió {motivo}: los cálculos NO están actualizados. Presione «Recalcular».", COLOR["aviso"])

    # --------------------------------------------------------------- infraestructura
    def estado_txt(self, t: str, color: str = COLOR["gris"]):
        self.estado.configure(text=t, text_color=color)

    def correr(self, fn: Callable, on_done: Callable, texto: str = "Calculando…"):
        """Ejecuta fn en un hilo; on_done(resultado, error) se llama en el hilo de la interfaz."""
        self.ocupado = True
        self.estado_txt(texto, COLOR["info"])

        def tarea():
            try:
                self.cola.put((on_done, fn(), None))
            except Exception as e:
                self.cola.put((on_done, None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
        threading.Thread(target=tarea, daemon=True).start()

    def trabajo(self, titulo: str, fn: Callable[["Contexto"], Any], al_terminar: Callable[[Any, Optional[str]], None],
                columnas: Optional[List[str]] = None, anchos: Optional[Dict[str, int]] = None) -> bool:
        """
        Ejecuta fn(ctx) en un hilo, con ventana «Calculando…» (progreso, tabla en vivo, registro y botón Cancelar).
        Solo UN trabajo a la vez: mientras corre, la ventana principal queda bloqueada para que los clics no lo rompan.
        """
        if self.ocupado:
            messagebox.showinfo("Hay un cálculo en curso", "Espere a que termine, o cancélelo en la ventana «Calculando…».")
            return False
        self.ocupado = True
        ven = VentanaProgreso(self, titulo, columnas, anchos)
        self.ven_prog = ven
        ctx = Contexto(self.cola_prog, ven.flag)
        self.estado_txt(titulo, COLOR["info"])

        def cb(res, err):
            self.ultimo_cancelado = ctx.cancelado()
            self.ven_prog = None
            try:
                ven.destroy()
            except Exception:
                pass
            al_terminar(res, err)

        def tarea():
            try:
                self.cola.put((cb, fn(ctx), None))
            except Exception as e:
                self.cola.put((cb, None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
        threading.Thread(target=tarea, daemon=True).start()
        return True

    def _sondear(self):
        try:
            while True:
                cb, res, err = self.cola.get_nowait()
                self.ocupado = False
                try:
                    cb(res, err)
                except Exception:
                    self.estado_txt("Error al mostrar resultados (ver bitácora).", COLOR["mal"])
                    self.bit.error(MOD, "Error en la interfaz: " + traceback.format_exc(limit=4))
        except queue.Empty:
            pass
        n = 0
        try:
            while n < 120:
                tipo, dato = self.cola_prog.get_nowait()
                if self.ven_prog is not None:
                    self.ven_prog.aplicar(tipo, dato)
                n += 1
        except queue.Empty:
            pass
        n = 0
        try:
            while n < 200:
                e = self.cola_log.get_nowait()
                self._log_agregar(e)
                if self.ven_prog is not None:
                    self.ven_prog.log(e.a_linea())
                n += 1
        except queue.Empty:
            pass
        self.after(150, self._sondear)

    def abrir_ayuda(self, clave: str):
        an = self.sv.obtener(self.pozo) if self.pozo else None
        ay = construir_ayuda(clave, an, self.sv)
        if self.ayuda_abierta is not None:
            try:
                self.ayuda_abierta.destroy()
            except Exception:
                pass
        self.ayuda_abierta = VentanaAyuda(self, ay)

    # ------------------------------------------------------------------ pozos y análisis
    def refrescar_pozos(self):
        ids = self.sv.pozos()
        if ids and (self.pozo not in ids):
            self.pozo = ids[0]
        self._refrescar_combo()
        self._pintar_resumen()
        self._cargar_formularios()
        self._pintar_pozo()

    def _al_elegir_pozo(self, v: str):
        self.pozo = None if v == "—" else v.split()[0]
        self._cargar_formularios()
        self._pintar_pozo()                           # NO se calcula solo: si no está al día, el aviso naranja lo dice
        if self.pozo and self._desact(self.pozo):
            self.estado_txt(f"{self.pozo} no está actualizado con los cálculos. Presione «Recalcular este pozo».", COLOR["aviso"])

    # ---- cálculo (siempre con ventana de progreso y bajo demanda)
    _COLS_PROG = ["Pozo", "Estado", "RPM_act", "RPM_opt", "Qo_act", "Qo_opt", "Limitante"]

    def _fila_prog(self, an: Analisis) -> Dict[str, Any]:
        o = an.opt
        est = {"OK": "OK", "DATOS_INSUFICIENTES": "faltan datos", "ERROR": "error"}.get(an.estado, an.estado)
        d = dict(Pozo=an.id_pozo, Estado=est, RPM_act="—", RPM_opt="—", Qo_act="—", Qo_opt="—", Limitante="—")
        if o is not None:
            d.update(RPM_act=fmt(o.rpm_actual, 0), RPM_opt=fmt(o.rpm_optima, 0), Qo_act=fmt(o.qo_actual, 0), Qo_opt=fmt(o.qo_optimo, 0),
                     Limitante=o.limitante or "—")
        return d

    def _calcular(self, ids: List[str], titulo: str):
        if not ids:
            return
        pm = self._pip_min_ui()

        def fn(ctx):
            self.sv.analizar_todos(pm, progreso=ctx.progreso, ids=ids, cancelado=ctx.cancelado,
                                   al_terminar_pozo=lambda an: ctx.fila(self._fila_prog(an)))
        self.trabajo(titulo, fn, lambda r, e: self._tras_analisis(e), self._COLS_PROG, {"Limitante": 150, "Estado": 110})

    def recalcular_pozo(self):
        if self.pozo:
            self._calcular([self.pozo], f"Calculando {self.pozo}…")
        else:
            messagebox.showinfo("Sin pozo", "No hay pozo seleccionado.")

    def recalcular_todos(self):
        self._calcular(self.sv.pozos(), "Calculando todos los pozos…")

    def recalcular_varios(self):
        ids = self.sv.pozos()
        if not ids:
            messagebox.showinfo("Sin pozos", "Todavía no hay pozos cargados.")
            return
        VentanaElegirPozos(self, ids, lambda sel: self._calcular(sel, f"Calculando {len(sel)} pozo(s)…"))

    analizar_todos = recalcular_todos                  # nombre antiguo (compatibilidad)

    def _tras_analisis(self, err: Optional[str]):
        if err:
            self.estado_txt("Error: " + err.splitlines()[0], COLOR["mal"])
            messagebox.showerror("Error de cálculo", err)
        elif self.ultimo_cancelado:
            self.estado_txt("Cálculo cancelado: los pozos que no se alcanzaron siguen SIN actualizar.", COLOR["aviso"])
        else:
            self.estado_txt(f"Cálculo listo ({datetime.now():%H:%M:%S}).", COLOR["ok"])
        self._refrescar_combo()
        self._pintar_resumen()
        self._pintar_pozo()

    def despues_de_guardar(self, entidad: str, clave: Dict[str, Any]):
        if entidad in ("geometria_pozo", "fluidos_pozo") and clave.get("id_pozo"):
            self.pozo = clave["id_pozo"]
        self.marcar_desactualizado(f"un dato de {self.pozo or 'un pozo'}")
        self._pintar_pozo()

    def _pip_min_ui(self) -> Optional[float]:
        try:
            t = self.e_pip.get().strip()
            if not t:
                return None
            v = parsear_numero(t)
            return None if np.isnan(v) else float(v)
        except Exception:
            return None

    def _pintar_pozo(self):
        an = self.sv.obtener(self.pozo) if self.pozo else None
        self._pintar_banner()
        for fn in (self._pintar_notas, self._pintar_pvt, self._pintar_nodal, self._pintar_fc, self._pintar_opt, self._pintar_sens):
            try:
                fn(an)
            except Exception:
                self.bit.error(MOD, f"Error pintando {fn.__name__}: " + traceback.format_exc(limit=3), self.pozo)

    # ------------------------------------------------------------------ archivos de datos
    def abrir_archivos(self, titulo: str = "Archivos de datos", nuevo: bool = False):
        if self.ocupado:
            return
        try:
            if self.ven_archivos is not None and self.ven_archivos.winfo_exists():
                self.ven_archivos.lift()
                self.ven_archivos.refrescar()
                return
        except Exception:
            pass
        self.ven_archivos = VentanaArchivos(self, titulo, nuevo)

    importar = abrir_archivos                          # nombre antiguo

    def nuevo_analisis(self):
        if self.ocupado:
            return
        if self.sv.pozos() and not messagebox.askyesno(
                "Nuevo análisis desde cero",
                "Se borrarán los datos importados de los Excel (REPORTE, Cierre, pruebas, sensor) y los cálculos.\n\n"
                "SE CONSERVAN: lo que usted escribió en los formularios, el catálogo de bombas, el PVT y la configuración.\n\n¿Continuar?"):
            return
        self.sv.nuevo_proyecto()
        self.pozo = None
        self.refrescar_pozos()
        self._pintar_pozo()
        self.estado_txt("Análisis nuevo: cargue los archivos con su botón y luego «Calcular todos los pozos».", COLOR["info"])
        self.abrir_archivos("Nuevo análisis · paso 1: cargue los archivos de datos", True)

    def cargar_slot(self, clave: str, ventana: Optional[Any] = None):
        nombre = next((e["nombre"] for e in self.sv.estado_archivos() if e["clave"] == clave), clave)
        rutas = filedialog.askopenfilenames(parent=ventana or self, title=f"Seleccione el archivo: {nombre}",
                                            filetypes=[("Excel", "*.xlsx *.xlsm *.xls"), ("Todos", "*.*")])
        if rutas:
            self.importar_archivos(list(rutas), clave)

    def importar_archivos(self, rutas: List[str], clave: Optional[str] = None):
        antes = {e["clave"]: e["cargado"] for e in self.sv.estado_archivos()}

        def fin(res, err):
            if err:
                messagebox.showerror("Error al importar", err)
                return
            self.refrescar_pozos()
            despues = {e["clave"]: e["cargado"] for e in self.sv.estado_archivos()}
            txt = f"Archivos: {res.archivos} · hojas: {res.hojas} · pozos: {len(res.pozos)}\nFilas: {res.filas}\n"
            if clave and not despues.get(clave):
                txt += "\n⚠ Este archivo no trajo datos de este tipo: no se reconoció ninguna hoja. Revise los nombres de las pestañas."
            if res.errores:
                txt += "\nAvisos:\n• " + "\n• ".join(res.errores[:15])
            messagebox.showinfo("Importación terminada", txt)
            self.marcar_desactualizado("los archivos de datos")
            try:
                if self.ven_archivos is not None and self.ven_archivos.winfo_exists():
                    self.ven_archivos.refrescar()
            except Exception:
                pass

        def fn(ctx):
            ctx.progreso(0, 0, "Leyendo y clasificando las hojas…")
            return self.sv.importar(rutas)
        self.trabajo("Importando archivos…", fn, fin)

    # ------------------------------------------------------------------ informe PDF
    def generar_informe(self):
        if self.ocupado:
            return
        if not self.sv.pozos():
            messagebox.showinfo("Sin datos", "No hay pozos cargados.")
            return
        pend = [p for p in self.sv.pozos() if self.sv.desactualizado(p)]
        if pend and not messagebox.askyesno("Hay pozos sin actualizar",
                                            f"Estos pozos no están calculados o están desactualizados: {', '.join(pend)}.\n\n"
                                            "El informe usará lo último que se calculó (los no calculados saldrán «sin analizar»). ¿Generar de todas formas?"):
            return
        ruta = filedialog.asksaveasfilename(title="Guardar informe PDF", defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
                                            initialfile=f"Informe_Nodal_{datetime.now():%Y%m%d_%H%M}.pdf")
        if not ruta:
            return

        def fin(res, err):
            if err:
                messagebox.showerror("Error al generar el informe", err)
                return
            if self.ultimo_cancelado:
                self.estado_txt("Informe cancelado.", COLOR["aviso"])
                return
            self.estado_txt(f"Informe guardado: {ruta}", COLOR["ok"])
            messagebox.showinfo("Informe listo", f"Se guardó en:\n{ruta}")
            try:
                import os
                os.startfile(ruta)                    # Windows
            except Exception:
                pass
        self.trabajo("Generando informe PDF…", lambda ctx: self.sv.informe_pdf(ruta, ctx.progreso, ctx.cancelado), fin)

    # =============================================================== RESUMEN
    def _tab_resumen(self):
        t = self.tabs.tab("Resumen")
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(2, weight=1)
        self.tab_res = TablaTree(t, ["Pozo", "Arena", "Bomba", "PVT", "Fc", "RPM_actual", "RPM_optima", "Qo_actual", "Qo_optimo", "Estado", "Calculo"],
                                 {"Bomba": 190, "Arena": 120, "Estado": 130, "PVT": 100, "Calculo": 170}, altura=7)
        self.tab_res.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        self.tab_res.tree.bind("<<TreeviewSelect>>", self._al_elegir_fila)
        f = ctk.CTkFrame(t, fg_color="transparent")
        f.grid(row=1, column=0, sticky="ew", pady=4)
        self.k_rpm = Tarjeta(f, self, "RPM óptima (VFD)", "opt")
        self.k_qo = Tarjeta(f, self, "Qo óptimo", "qo_actual")
        self.k_pip = Tarjeta(f, self, "PIP · Pwf (RPM actuales)", "pip_pwf")
        self.k_fc = Tarjeta(f, self, "Factor Fc", "fc")
        self.k_lim = Tarjeta(f, self, "Candado limitante", "cand_PIP")
        for i, k in enumerate((self.k_rpm, self.k_qo, self.k_pip, self.k_fc, self.k_lim)):
            k.grid(row=0, column=i, padx=4, sticky="nsew")
            f.grid_columnconfigure(i, weight=1)
        g = ctk.CTkFrame(t, fg_color="transparent")
        g.grid(row=2, column=0, sticky="nsew")
        g.grid_columnconfigure(0, weight=1)
        g.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(g, text="NOTAS DEL ANALISTA — datos que faltan, valores asumidos y puntos a verificar (pozo seleccionado)",
                     font=ctk.CTkFont(size=13, weight="bold"), text_color=COLOR["aviso"]).grid(row=0, column=0, sticky="w", padx=6)
        self.notas = PanelNotas(g, altura=260)
        self.notas.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)

    def _al_elegir_fila(self, _e=None):
        sel = self.tab_res.tree.selection()
        if sel:
            pz = self.tab_res.tree.item(sel[0])["values"][0]
            if str(pz) != self.pozo:
                self.pozo = str(pz)
                self._refrescar_combo()
                self._cargar_formularios()
                self._pintar_pozo()

    def _pintar_resumen(self):
        df = self.sv.tabla_resumen()

        def tag(r):
            e = r["Estado"]
            if "DESACTUALIZADO" in str(r.get("Calculo", "")):
                return "ambar"
            return "verde" if e == "OK" else "rojo" if e in ("error", "faltan datos") else "ambar" if e != "sin analizar" else ""
        self.tab_res.llenar(df, tag)

    def _pintar_notas(self, an: Optional[Analisis]):
        self.notas.mostrar(an.comentarios if an else [], "Seleccione un pozo y espere el análisis." if an is None else
                           "Sin notas: todos los datos necesarios están cargados.")
        if an is None or an.estado != "OK":
            for k in (self.k_rpm, self.k_qo, self.k_pip, self.k_fc, self.k_lim):
                k.poner("—", an.error if an and an.error else "sin análisis")
            return
        o, s = an.opt, an.sim_actual or {}
        incompleto = "" if o.completo else "RESULTADO INCOMPLETO (candados sin evaluar)"
        if o.estado == "SIN_SOLUCION_SEGURA":
            self.k_rpm.poner("Sin solución", "ningún RPM cumple los candados", COLOR["mal"], incompleto)
            self.k_qo.poner("—", f"actual (modelo): {fmt(o.qo_actual, 0)} BNPD")
        else:
            self.k_rpm.poner(f"{fmt(o.rpm_optima, 0)} RPM", f"{fmt(o.hz_optima, 1)} Hz · actual {fmt(o.rpm_actual, 0)} RPM", COLOR["ok"], incompleto)
            self.k_qo.poner(f"{fmt(o.qo_optimo, 0)} BNPD", f"actual {fmt(o.qo_actual, 0)} · Δ {fmt(o.delta_qo, 0)}", COLOR["ok"], incompleto)
        self.k_pip.poner(f"{fmt(s.get('pip_psi'), 0)} · {fmt(s.get('pwf_psi'), 0)} psi", "estimadas (sin sensor de fondo)", None, "")
        self.k_fc.poner(fmt(an.fc.fc, 3), an.fc.ruta.replace("_", " "), None, ETIQUETA_BOMBA_NUEVA if an.fc.etiqueta_ui else "")
        self.k_lim.poner(NOMBRES_CANDADO.get(o.limitante, "—") if o.limitante else "—", "fija el tope de RPM")

    # =============================================================== DATOS
    def _tab_datos(self):
        t = self.tabs.tab("Datos")
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(t, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(top, text="Cada campo muestra un EJEMPLO y su UNIDAD; a la derecha verá cómo el programa interpretó lo que escribió. "
                     "* = obligatorio.", text_color=COLOR["gris"], wraplength=900, justify="left").pack(side="left", padx=6)
        ctk.CTkButton(top, text="Exportar plantilla Excel", width=170, command=self._exportar_plantilla).pack(side="right", padx=6)
        self.sub = ctk.CTkTabview(t, fg_color=COLOR["fondo"])
        self.sub.grid(row=1, column=0, sticky="nsew")
        self.forms: Dict[str, Formulario] = {}
        for ent, nombre in (("geometria_pozo", "Geometría del pozo"), ("fluidos_pozo", "Fluidos del pozo"),
                            ("catalogo_bomba", "Catálogo de bombas"), ("pvt_lab", "PVT de laboratorio")):
            tab = self.sub.add(nombre)
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(1, weight=1)
            if ent in ("catalogo_bomba", "pvt_lab"):
                fila = ctk.CTkFrame(tab, fg_color="transparent")
                fila.grid(row=0, column=0, sticky="w")
                ctk.CTkLabel(fila, text="Registro existente:").pack(side="left", padx=4)
                om = ctk.CTkOptionMenu(fila, values=["(nuevo)"], width=280, command=lambda v, e=ent: self._elegir_registro(e, v))
                om.pack(side="left", padx=4)
                setattr(self, "om_" + ent, om)
            fm = Formulario(tab, self, ent)
            fm.grid(row=1, column=0, sticky="nsew")
            self.forms[ent] = fm
        tab = self.sub.add("Datos importados")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)
        fila = ctk.CTkFrame(tab, fg_color="transparent")
        fila.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(fila, text="Tabla:").pack(side="left", padx=4)
        self.om_tabla = ctk.CTkOptionMenu(fila, values=["reporte_estado", "cierre_mensual", "bombas_instaladas", "pruebas_pozo", "sensor_fondo",
                                                        "pvt_laboratorio", "calibracion_fc", "optimizacion_rpm"], width=220, command=self._ver_tabla)
        self.om_tabla.pack(side="left", padx=4)
        self.lbl_tabla = ctk.CTkLabel(fila, text="", text_color=COLOR["gris"])
        self.lbl_tabla.pack(side="left", padx=8)
        self.vis_tabla = TablaTree(tab, ["—"])
        self.vis_tabla.grid(row=1, column=0, sticky="nsew")

    def _exportar_plantilla(self):
        r = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile="plantilla_datos_manuales.xlsx", filetypes=[("Excel", "*.xlsx")])
        if r:
            try:
                self.sv.exportar_plantilla(r)
                messagebox.showinfo("Plantilla", f"Plantilla guardada en:\n{r}")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def _cargar_formularios(self):
        pz = self.pozo
        for ent in ("geometria_pozo", "fluidos_pozo"):
            self.forms[ent].cargar({"id_pozo": pz} if pz else {})
        try:
            cat = self.sv.db.leer_tabla(ENTIDADES["catalogo_bomba"].tabla)
            vals = ["(nuevo)"] + [f"{r.marca} | {r.modelo}" for r in cat.itertuples()]
            self.om_catalogo_bomba.configure(values=vals)
            lab = self.sv.db.listar_pvt_lab()
            self.om_pvt_lab.configure(values=["(nuevo)"] + list(lab["id_muestra"]))
            b = self.sv.db.bomba_actual(pz) if pz else None
            if b and self.forms["catalogo_bomba"]._leer("marca") == "":
                self._elegir_registro("catalogo_bomba", f"{b.get('marca')} | {b.get('modelo')}")
        except Exception:
            pass
        self._ver_tabla(self.om_tabla.get())

    def _elegir_registro(self, ent: str, v: str):
        fm = self.forms[ent]
        if v == "(nuevo)":
            fm.limpiar()
        elif ent == "catalogo_bomba":
            marca, modelo = [x.strip() for x in v.split("|", 1)]
            fm.cargar({"marca": marca, "modelo": modelo})
        else:
            fm.cargar({"id_muestra": v})

    def _ver_tabla(self, nombre: str):
        try:
            df = self.sv.db.leer_tabla(nombre)
            if self.pozo and "id_pozo" in df.columns:
                df = df[df["id_pozo"] == self.pozo]
            df = df.tail(300)
            cols = [c for c in df.columns if c not in ("detalle",)][:14] or ["—"]
            nuevo = TablaTree(self.vis_tabla.master, cols, {c: 110 for c in cols})
            self.vis_tabla.destroy()
            self.vis_tabla = nuevo
            nuevo.grid(row=1, column=0, sticky="nsew")
            nuevo.llenar(df)
            self.lbl_tabla.configure(text=f"{len(df)} fila(s)" + (f" del pozo {self.pozo}" if self.pozo and "id_pozo" in df.columns else ""))
        except Exception as e:
            self.lbl_tabla.configure(text=f"No se pudo leer: {e}")

    # =============================================================== PVT
    def _tab_pvt(self):
        t = self.tabs.tab("PVT")
        t.grid_columnconfigure((0, 1), weight=1)
        t.grid_rowconfigure(3, weight=1)
        self.ban_pvt = BannerNotas(t, self, ("PVT",))
        self.ban_pvt.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        f = ctk.CTkFrame(t, fg_color="transparent")
        f.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.p_origen = Tarjeta(f, self, "Origen del PVT", "pvt_origen", 300)
        self.p_pb = Tarjeta(f, self, "Pb · Rs · Bo", "pvt_pb", 300)
        self.p_mu = Tarjeta(f, self, "Viscosidad μ a Tyac", "pvt_visc", 260)
        self.p_mez = Tarjeta(f, self, "Mezcla con diluente", "pvt_mezcla", 260)
        for i, k in enumerate((self.p_origen, self.p_pb, self.p_mu, self.p_mez)):
            k.grid(row=0, column=i, padx=4, sticky="nsew")
            f.grid_columnconfigure(i, weight=1)
        c = ctk.CTkFrame(t, fg_color="transparent")
        c.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ctk.CTkLabel(c, text="Cotejo de correlaciones contra el laboratorio (EAP = error absoluto promedio)", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=6)
        BotonAyuda(c, self, "pvt_visc").pack(side="left")
        self.tab_cot = TablaTree(t, ["propiedad", "nombre", "n", "eap_pct", "eap_op_pct", "sesgo_pct", "seleccionada", "nota"],
                                 {"nombre": 220, "nota": 340, "propiedad": 100}, altura=6)
        self.tab_cot.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=4)
        self.g_mu = Grafico(t, 5.6, 3.1)
        self.g_mu.grid(row=4, column=0, sticky="nsew", padx=4, pady=4)
        self.g_rs = Grafico(t, 5.6, 3.1)
        self.g_rs.grid(row=4, column=1, sticky="nsew", padx=4, pady=4)
        t.grid_rowconfigure(4, weight=1)

    def _pintar_pvt(self, an: Optional[Analisis]):
        self.ban_pvt.mostrar(an)
        if an is None or an.perfil is None:
            for k in (self.p_origen, self.p_pb, self.p_mu, self.p_mez):
                k.poner("—")
            self.tab_cot.limpiar()
            for g in (self.g_mu, self.g_rs):
                g.fig.clear()
                g.dibujar()
            return
        per = an.perfil
        self.p_origen.poner({"NIVEL_1_POZO": "Nivel 1 · propio", "NIVEL_2_ARENA": "Nivel 2 · de la arena", "NIVEL_3_SINTETICO": "Nivel 3 · sintético XHO"}[per.origen],
                            f"{per.api:g} °API · γg {per.sgg:g} · Tyac {per.tyac_f:g} °F" + (f" · muestra {per.muestra.id_muestra}" if per.muestra else ""),
                            COLOR["ok"] if per.origen == "NIVEL_1_POZO" else COLOR["aviso"] if per.origen == "NIVEL_2_ARENA" else COLOR["mal"],
                            "" if per.origen == "NIVEL_1_POZO" else "Sin muestra propia: ver «?»")
        self.p_pb.poner(f"Pb {fmt(per.pb_psia, 0)} psia", f"Rs {fmt(per.rs_b, 0)} scf/STB · Bo {fmt(per.bo_b, 3)}")
        self.p_mu.poner(f"{fmt(float(per.mu_oil(per.pb_psia, per.tyac_f)), 0)} cP", f"muerto {fmt(float(per.mu_muerto(per.tyac_f)), 0)} cP a {per.tyac_f:g} °F")
        s = an.sim_actual
        if s and an.pozo.par.qdil > 0:
            mz = per.mezcla_con_diluente(per.pb_psia, s["t_bomba_f"], s["qo_bnpd"], an.pozo.par.qdil, an.pozo.par.api_dil, an.pozo.par.visc_dil)
            self.p_mez.poner(f"{fmt(float(np.mean(mz['mu_mezcla_cp'])), 0)} cP", f"x diluente = {fmt(mz['x_diluente'], 2)} · Lederer")
        else:
            self.p_mez.poner("Sin diluente", "no aplica")
        c = per.cotejo
        self.tab_cot.llenar(c.tabla if c is not None else None, lambda r: "verde" if bool(r.get("seleccionada")) else "", nd=1)
        cv = self.sv.curvas_pvt(an)
        if cv:
            fig = self.g_mu.fig
            fig.clear()
            ax = fig.add_subplot(111)
            ax.semilogy(cv["T"], cv["mu_muerto"], label="μ muerto (modelo)", color="#6a1b9a")
            ax.semilogy(cv["T"], cv["mu_vivo"], label="μ vivo a Pb (modelo)", color="#2e7d32")
            if cv["lab_muerto"] is not None and len(cv["lab_muerto"][0]):
                ax.semilogy(*cv["lab_muerto"], "o", color="#6a1b9a", label="laboratorio muerto")
            if cv["lab_vivo"] is not None:
                ax.semilogy(cv["lab_vivo"][0], cv["lab_vivo"][1], "s", color="#2e7d32", label="laboratorio vivo")
            ax.axvline(cv["tyac"], color="#c62828", ls="--", lw=1, label="Tyac")
            ax.set_xlabel("Temperatura (°F)")
            ax.set_ylabel("Viscosidad (cP)")
            ax.set_title("Viscosidad del crudo vs temperatura", fontsize=10)
            ax.grid(alpha=.3, which="both")
            ax.legend(fontsize=7)
            self.g_mu.dibujar()
            fig = self.g_rs.fig
            fig.clear()
            ax = fig.add_subplot(111)
            ax.plot(cv["P"], cv["rs"], color="#1565c0", label="Rs (scf/STB)")
            ax.set_xlabel("Presión (psia)")
            ax.set_ylabel("Rs (scf/STB)", color="#1565c0")
            ax.axvline(cv["pb"], color="#c62828", ls="--", lw=1, label="Pb")
            ax2 = ax.twinx()
            ax2.plot(cv["P"], cv["bo"], color="#ef6c00", label="Bo (bbl/STB)")
            ax2.set_ylabel("Bo (bbl/STB)", color="#ef6c00")
            ax.set_title("Rs y Bo vs presión", fontsize=10)
            ax.grid(alpha=.3)
            self.g_rs.dibujar()

    # =============================================================== NODAL
    def _tab_nodal(self):
        t = self.tabs.tab("Nodal")
        t.grid_columnconfigure((0, 1), weight=1)
        t.grid_rowconfigure(3, weight=3)
        t.grid_rowconfigure(4, weight=1)
        self.ban_nodal = BannerNotas(t, self, ("IPR", "VLP", "BOMBA"))
        self.ban_nodal.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        f = ctk.CTkFrame(t, fg_color="transparent")
        f.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.n_ipr = Tarjeta(f, self, "IPR (oferta)", "ipr", 240)
        self.n_pd = Tarjeta(f, self, "Presión de descarga", "vlp", 240)
        self.n_dp = Tarjeta(f, self, "ΔP de la bomba", "dp_bomba", 240)
        self.n_tq = Tarjeta(f, self, "Torque", "torque", 240)
        self.n_pip = Tarjeta(f, self, "PIP · Pwf", "pip_pwf", 240)
        for i, k in enumerate((self.n_ipr, self.n_pd, self.n_dp, self.n_tq, self.n_pip)):
            k.grid(row=0, column=i, padx=3, sticky="nsew")
            f.grid_columnconfigure(i, weight=1)
        # --- controles del nodal
        c = ctk.CTkFrame(t, fg_color=COLOR["tarjeta"], border_width=1, border_color=COLOR["borde"], corner_radius=8)
        c.grid(row=2, column=0, columnspan=2, sticky="ew", padx=4, pady=2)
        self.seg_y = ctk.CTkSegmentedButton(c, values=["PIP (succión)", "Pwf (fondo)"], command=lambda v: self._redibujar_nodal())
        self.seg_y.set("PIP (succión)")
        self.seg_y.pack(side="left", padx=8, pady=6)
        self.chk_nodal: Dict[str, Any] = {}
        for k, txt in (("oferta", "Oferta (yacimiento)"), ("demanda", "Demanda (sistema)"), ("limite", "Límite ΔP bomba"), ("zona", "Zona operable")):
            v = tk.BooleanVar(value=True)
            self.chk_nodal[k] = v
            ctk.CTkCheckBox(c, text=txt, variable=v, width=20, command=self._redibujar_nodal).pack(side="left", padx=6)
        ctk.CTkLabel(c, text="  ¿Y si la bomba gira a", font=ctk.CTkFont(weight="bold")).pack(side="left")
        self.sl_rpm = ctk.CTkSlider(c, from_=20, to=300, number_of_steps=280, width=190, command=self._al_mover_rpm)
        self.sl_rpm.set(150)
        self.sl_rpm.pack(side="left", padx=4)
        self.lbl_rpm = ctk.CTkLabel(c, text="— RPM?", width=70)
        self.lbl_rpm.pack(side="left")
        ctk.CTkButton(c, text="Quitar", width=60, fg_color=COLOR["gris"], command=self._quitar_whatif).pack(side="left", padx=4)
        ctk.CTkButton(c, text="Excel", width=60, command=self._exportar_nodal_xlsx).pack(side="right", padx=4)
        ctk.CTkButton(c, text="CSV", width=50, command=self._exportar_nodal_csv).pack(side="right", padx=2)
        ctk.CTkLabel(c, text="Exportar curvas:").pack(side="right", padx=2)
        BotonAyuda(c, self, "nodal_grafico").pack(side="right", padx=6)
        self.lbl_wi = ctk.CTkLabel(c, text="", anchor="w", font=ctk.CTkFont(size=11), text_color=COLOR["info"])
        self.lbl_wi.pack(side="bottom", fill="x", padx=10)
        # --- gráficos y tabla
        self.g_nodal = Grafico(t, 5.6, 3.8)
        self.g_nodal.grid(row=3, column=0, sticky="nsew", padx=4, pady=4)
        self.g_lim = Grafico(t, 5.6, 3.8)
        self.g_lim.grid(row=3, column=1, sticky="nsew", padx=4, pady=4)
        self.tab_nodal = TablaTree(t, ["qo", "q_bomba", "rpm_eq", "hz_eq", "pwf", "pip", "p_desc", "dp_req", "pip_lim"], altura=5)
        self.tab_nodal.grid(row=4, column=0, columnspan=2, sticky="nsew", padx=4, pady=2)
        self.nodal_an: Optional[Analisis] = None
        self.nodal_df: Optional[pd.DataFrame] = None
        self._nodal_key: Any = None
        self._hover: Any = None
        self._whatif = False
        self._job_rd: Any = None

    def _al_mover_rpm(self, v):
        self._whatif = True
        self.lbl_rpm.configure(text=f"{float(v):.0f} RPM?")
        if self._job_rd is not None:
            try:
                self.after_cancel(self._job_rd)
            except Exception:
                pass
        self._job_rd = self.after(70, self._redibujar_nodal)             # espera a que deje de mover el control

    def _quitar_whatif(self):
        self._whatif = False
        an = self.nodal_an
        if an is not None and an.pozo is not None and an.pozo.par.rpm_actual:
            self.sl_rpm.set(an.pozo.par.rpm_actual)
        self.lbl_rpm.configure(text="— RPM?")
        self._redibujar_nodal()

    def _redibujar_nodal(self):
        an, df = self.nodal_an, self.nodal_df
        self._job_rd = None
        if an is None or df is None or an.pozo is None or an.sim_actual is None:
            return
        try:
            y = "Pwf" if self.seg_y.get().startswith("Pwf") else "PIP"
            refs = [("Actual", an.sim_actual, COL_NODAL["actual"], "o")]
            if an.sim_opt:
                refs.append(("Óptimo", an.sim_opt, COL_NODAL["optimo"], "*"))
            self.lbl_wi.configure(text="")
            if self._whatif:
                rpm = float(self.sl_rpm.get())
                sim = an.pozo.simular(rpm)
                refs.append((f"¿Y si? {rpm:.0f} RPM", sim, COL_NODAL["demanda"], "D"))
                par = an.pozo.par
                ctx = f"Con {rpm:.0f} RPM: Qo {fmt(sim['qo_bnpd'], 0)} BNPD · PIP {fmt(sim['pip_psi'], 0)} psi · ΔP bomba {fmt(sim['dp_bomba_psi'], 0)} psi · torque {fmt(sim['torque_ftlb'], 0)} ft·lb"
                avisos = []
                if par.dp_max_bomba and sim["dp_bomba_psi"] > par.dp_max_bomba:
                    avisos.append("supera el ΔP máx. del estator")
                tm = [x for x in (par.torque_max_cabilla, par.torque_max_bomba) if x]
                if tm and sim["torque_ftlb"] > min(tm):
                    avisos.append("supera el torque máximo")
                self.lbl_wi.configure(text=ctx + (("  ⚠ " + "; ".join(avisos)) if avisos else ""),
                                      text_color=COLOR["mal"] if avisos else COLOR["info"])
            mostrar = {k: v.get() for k, v in self.chk_nodal.items()}
            if self._hover is not None and self._hover.cid is not None:
                try:
                    self.g_nodal.canvas.mpl_disconnect(self._hover.cid)
                except Exception:
                    pass
            series = dibujar_nodal(self.g_nodal.fig, df, an.pozo.par, refs, y, mostrar, titulo=f"{an.id_pozo}: nodal en la bomba (oferta vs demanda)")
            self._hover = Hover(self.g_nodal.fig, series).conectar(self.g_nodal.canvas)
            self.g_nodal.dibujar()
        except Exception:
            self.bit.error(MOD, "Error dibujando el nodal: " + traceback.format_exc(limit=3), self.pozo)

    def _exportar_nodal_csv(self):
        if self.nodal_df is None:
            messagebox.showinfo("Sin datos", "Calcule el pozo primero.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")], initialfile=f"nodal_{self.pozo}.csv")
        if ruta:
            self.nodal_df.to_csv(ruta, index=False, sep=";", decimal=",", encoding="utf-8-sig")
            self.estado_txt(f"Curvas guardadas en {ruta}", COLOR["ok"])

    def _exportar_nodal_xlsx(self):
        an = self.nodal_an
        if self.nodal_df is None or an is None:
            messagebox.showinfo("Sin datos", "Calcule el pozo primero.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")], initialfile=f"nodal_{self.pozo}.xlsx")
        if not ruta:
            return
        try:
            pts = [dict(punto="Actual", **{k: an.sim_actual.get(k) for k in ("rpm", "qo_bnpd", "pwf_psi", "pip_psi", "p_descarga_psi", "dp_bomba_psi", "torque_ftlb")})]
            if an.sim_opt:
                pts.append(dict(punto="Óptimo", **{k: an.sim_opt.get(k) for k in ("rpm", "qo_bnpd", "pwf_psi", "pip_psi", "p_descarga_psi", "dp_bomba_psi", "torque_ftlb")}))
            with pd.ExcelWriter(ruta) as w:
                self.nodal_df.to_excel(w, sheet_name="Curvas nodal", index=False)
                pd.DataFrame(pts).to_excel(w, sheet_name="Puntos de operación", index=False)
                if an.curva_ipr is not None:
                    an.curva_ipr.to_excel(w, sheet_name="IPR", index=False)
            self.estado_txt(f"Curvas guardadas en {ruta}", COLOR["ok"])
        except Exception as e:
            messagebox.showerror("No se pudo guardar", str(e))

    def _pintar_nodal(self, an: Optional[Analisis]):
        self.ban_nodal.mostrar(an)
        ok = an is not None and an.estado == "OK" and an.sim_actual
        if not ok:
            for k in (self.n_ipr, self.n_pd, self.n_dp, self.n_tq, self.n_pip):
                k.poner("—")
            self.nodal_an, self.nodal_df, self._nodal_key = None, None, None
            self.tab_nodal.limpiar()
            for g in (self.g_nodal, self.g_lim):
                g.fig.clear()
                g.dibujar()
            return
        s, ipr, par, o = an.sim_actual, an.pozo.ipr, an.pozo.par, an.opt
        self.n_ipr.poner(f"J = {fmt(ipr.j, 2)} bpd/psi", f"{ipr.fuente} · qmax {fmt(ipr.qmax, 0)} BNPD · P* {fmt(par.p_est, 0)} psi")
        self.n_pd.poner(f"{fmt(s['p_descarga_psi'], 0)} psi", f"Pwh {fmt(par.pwh, 0)} + fricción {fmt(s['dp_friccion_psi'], 0)} + hidrostática {fmt(s['dp_hidrostatica_psi'], 0)}")
        self.n_dp.poner(f"{fmt(s['dp_bomba_psi'], 0)} psi", f"máx. estator: {fmt(par.dp_max_bomba, 0) if par.dp_max_bomba else 'NO CARGADO'}",
                        None, "" if par.dp_max_bomba else "Candado ΔP sin evaluar")
        self.n_tq.poner(f"{fmt(s['torque_ftlb'], 0)} ft·lb", f"medido {fmt(par.torque_medido, 0)} · k = {fmt(an.pozo.k_torque, 1)}",
                        None, "k fuera de lo normal: ver «?»" if an.pozo.k_torque >= 20 else "")
        self.n_pip.poner(f"{fmt(s['pip_psi'], 0)} · {fmt(s['pwf_psi'], 0)} psi", "PIP · Pwf a RPM actuales", None, "Estimadas, sin sensor")
        key = (an.id_pozo, an.hora, an.version)
        if self._nodal_key != key:                                         # curvas: ~0.4 s, solo si cambió el cálculo
            try:
                self.nodal_df = curvas_nodales(an.pozo)
            except Exception:
                self.nodal_df = None
                self.bit.error(MOD, "Error calculando curvas del nodal: " + traceback.format_exc(limit=3), an.id_pozo)
            self._nodal_key = key
            self.tab_nodal.llenar(self.nodal_df, nd=1)
            self._whatif = False
            self.lbl_rpm.configure(text="— RPM?")
            cu0 = o.curva if o is not None and o.curva is not None and len(o.curva) else None
            lo, hi = (float(cu0["rpm"].min()), float(cu0["rpm"].max())) if cu0 is not None else (20.0, 300.0)
            lo, hi = max(5.0, min(lo, par.rpm_actual or lo)), max(hi, par.rpm_actual or hi)
            self.sl_rpm.configure(from_=lo, to=hi, number_of_steps=max(2, int(hi - lo)))
            self.sl_rpm.set(par.rpm_actual or lo)
        self.nodal_an = an
        self._redibujar_nodal()
        cu = o.curva if o.curva is not None and len(o.curva) else None
        fig = self.g_lim.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if cu is not None:
            ax.plot(cu["rpm"], cu["dp_bomba_psi"], color="#6a1b9a", label="ΔP bomba (psi)")
            if par.dp_max_bomba:
                ax.axhline(par.dp_max_bomba, color="#6a1b9a", ls="--", lw=1, label="ΔP máx. estator")
            ax.set_xlabel("RPM")
            ax.set_ylabel("ΔP bomba (psi)", color="#6a1b9a")
            ax2 = ax.twinx()
            ax2.plot(cu["rpm"], cu["torque_ftlb"], color="#ef6c00", label="Torque (ft·lb)")
            tm = par.torque_max_cabilla or par.torque_max_bomba
            if tm:
                ax2.axhline(tm, color="#ef6c00", ls="--", lw=1, label="Torque máx.")
            ax2.set_ylabel("Torque (ft·lb)", color="#ef6c00")
            ax.axvline(par.rpm_actual, color="grey", ls=":", lw=1)
            ax.set_title("ΔP y torque contra RPM (con límites si están cargados)", fontsize=10)
            ax.grid(alpha=.3)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=7)
        self.g_lim.dibujar()

    # =============================================================== BOMBA Y FC
    def _tab_fc(self):
        t = self.tabs.tab("Bomba y Fc")
        t.grid_columnconfigure((0, 1), weight=1)
        t.grid_rowconfigure(3, weight=1)
        self.ban_fc = BannerNotas(t, self, ("FC", "BOMBA", "DATOS"))
        self.ban_fc.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        self.lbl_nueva = ctk.CTkLabel(t, text="", font=ctk.CTkFont(size=13, weight="bold"), anchor="w")
        self.lbl_nueva.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8)
        f = ctk.CTkFrame(t, fg_color="transparent")
        f.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.f_fc = Tarjeta(f, self, "Fc calibrado", "fc", 260)
        self.f_eap = Tarjeta(f, self, "EAP vs última prueba", "fc", 260)
        self.f_bomba = Tarjeta(f, self, "Bomba actual", "fc", 300)
        self.f_val = Tarjeta(f, self, "Validación con sensor", "validacion", 300)
        for i, k in enumerate((self.f_fc, self.f_eap, self.f_bomba, self.f_val)):
            k.grid(row=0, column=i, padx=4, sticky="nsew")
            f.grid_columnconfigure(i, weight=1)
        self.tab_hist = TablaTree(t, ["fecha", "fuente", "bomba_estado", "cap", "rpm", "qo_bnpd", "q_bomba", "fc"],
                                  {"bomba_estado": 220, "fuente": 120}, altura=8)
        self.tab_hist.grid(row=3, column=0, sticky="nsew", padx=4, pady=4)
        self.g_fc = Grafico(t, 5.6, 3.4)
        self.g_fc.grid(row=3, column=1, sticky="nsew", padx=4, pady=4)

    def _pintar_fc(self, an: Optional[Analisis]):
        self.ban_fc.mostrar(an)
        if an is None or an.fc is None:
            for k in (self.f_fc, self.f_eap, self.f_bomba, self.f_val):
                k.poner("—")
            self.lbl_nueva.configure(text="")
            self.tab_hist.limpiar()
            self.g_fc.fig.clear()
            self.g_fc.dibujar()
            return
        fc = an.fc
        self.lbl_nueva.configure(text=("⚠ " + ETIQUETA_BOMBA_NUEVA) if fc.etiqueta_ui else
                                 f"✔ Calibrado con {fc.n_datos} prueba(s) física(s) posteriores a la activación de la bomba actual",
                                 text_color=COLOR["aviso"] if fc.etiqueta_ui else COLOR["ok"])
        self.f_fc.poner(fmt(fc.fc, 3), f"{fc.ruta.replace('_', ' ')} · modelo {fc.modelo}", None, "Estimado, no medido" if fc.etiqueta_ui else "")
        if fc.eap_pct is None:
            self.f_eap.poner("n/a", "no hay prueba física con que comparar")
        else:
            self.f_eap.poner(f"{fmt(fc.eap_pct, 1)} %", "objetivo < 5 %", COLOR["ok"] if fc.cumple_eap else COLOR["mal"])
        self.f_bomba.poner(str(fc.bomba), f"activada: {fc.fecha_activacion}")
        sn = an.sensor or {}
        if sn.get("disponible"):
            self.f_val.poner(f"PIP {fmt(sn['eap_pip_pct'], 0)} % · Pd {fmt(sn['eap_pd_pct'], 0)} %", f"{sn['n']} registros · EAP", None, "Indicativo (bomba inferida)")
        else:
            self.f_val.poner("Sin sensor", sn.get("motivo", ""))
        h = an.hist_fc
        self.tab_hist.llenar(h, lambda r: "ambar" if str(r.get("fuente", "")).upper().startswith("EST") else "", nd=3)
        fig = self.g_fc.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if h is not None and len(h):
            hh = h.copy()
            hh["fecha"] = pd.to_datetime(hh["fecha"], errors="coerce")
            hh = hh.dropna(subset=["fecha", "fc"])
            if len(hh):
                ax.plot(hh["fecha"], hh["fc"], "o-", color="#1565c0", label="Fc por prueba")
        ax.axhline(fc.fc, color="#c62828", ls="--", label=f"Fc usado {fc.fc:.3f}")
        ax.set_ylabel("Fc")
        ax.set_title("Historial de Fc", fontsize=10)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        fig.autofmt_xdate()
        self.g_fc.dibujar()

    # =============================================================== OPTIMIZADOR
    def _tab_opt(self):
        t = self.tabs.tab("Optimizador")
        t.grid_columnconfigure((0, 1), weight=1)
        t.grid_rowconfigure(4, weight=1)
        self.ban_opt = BannerNotas(t, self, ("OPT", "DATOS"))
        self.ban_opt.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        c = ctk.CTkFrame(t, fg_color="transparent")
        c.grid(row=1, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(c, text="PIP mínima (psi):", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=6)
        self.e_pip = ctk.CTkEntry(c, width=90, placeholder_text="Ej: 0 (sin mínimo)")
        self.e_pip.pack(side="left")
        ctk.CTkLabel(c, text="vacío = valor de Configuración (pip_min_psi)", text_color=COLOR["gris"]).pack(side="left", padx=6)
        ctk.CTkButton(c, text="Optimizar este pozo", width=150, command=self.recalcular_pozo).pack(side="left", padx=6)
        self.lbl_res = ctk.CTkLabel(c, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_res.pack(side="left", padx=14)
        BotonAyuda(c, self, "opt").pack(side="right", padx=6)
        self.sem = ctk.CTkFrame(t, fg_color=COLOR["tarjeta"], border_width=1, border_color=COLOR["borde"], corner_radius=8)
        self.sem.grid(row=2, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        for j in range(4):
            self.sem.grid_columnconfigure(j, weight=1)
        self.sem_w: Dict[str, Dict[str, Any]] = {}
        for j, cl in enumerate(("PIP", "TORQUE", "DELTA_P", "FRECUENCIA")):
            cf = ctk.CTkFrame(self.sem, fg_color="transparent")
            cf.grid(row=0, column=j, sticky="nsew", padx=8, pady=6)
            h = ctk.CTkFrame(cf, fg_color="transparent")
            h.pack(fill="x")
            ctk.CTkLabel(h, text=NOMBRES_CANDADO[cl], font=ctk.CTkFont(weight="bold")).pack(side="left")
            BotonAyuda(h, self, f"cand_{cl}").pack(side="right")
            w = dict(act=ctk.CTkLabel(cf, text="", anchor="w", justify="left", wraplength=290, font=ctk.CTkFont(size=12)),
                     opt=ctk.CTkLabel(cf, text="", anchor="w", justify="left", wraplength=290, font=ctk.CTkFont(size=12)),
                     nota=ctk.CTkLabel(cf, text="", anchor="w", justify="left", wraplength=290, font=ctk.CTkFont(size=10), text_color=COLOR["gris"]))
            for x in w.values():
                x.pack(fill="x")
            self.sem_w[cl] = w
        h = ctk.CTkFrame(t, fg_color="transparent")
        h.grid(row=3, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(h, text="Escenarios de sensibilidad (¿qué pasa si la PIP mínima fuera menor?)", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=6)
        BotonAyuda(h, self, "escenarios").pack(side="left")
        self.tab_esc = TablaTree(t, ["pip_min_psi", "rpm_optima", "qo_bnpd", "pip_psi", "pwf_psi", "limitante"], {"limitante": 160}, altura=6)
        self.tab_esc.grid(row=4, column=0, sticky="nsew", padx=4)
        self.txt_ref = ctk.CTkLabel(t, text="", anchor="nw", justify="left", wraplength=560, font=ctk.CTkFont(size=12))
        self.txt_ref.grid(row=4, column=1, sticky="nsew", padx=8)
        h = ctk.CTkFrame(t, fg_color="transparent")
        h.grid(row=5, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(h, text="Curva Qo vs RPM (zona factible = verde)", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=6)
        self.g_opt = Grafico(t, 11, 2.8)
        self.g_opt.grid(row=6, column=0, columnspan=2, sticky="ew", padx=4, pady=4)

    def _pintar_opt(self, an: Optional[Analisis]):
        self.ban_opt.mostrar(an)
        ok = an is not None and an.estado == "OK" and an.opt is not None
        for cl, w in self.sem_w.items():
            for x in w.values():
                x.configure(text="")
        self.tab_esc.limpiar()
        self.txt_ref.configure(text="")
        self.g_opt.fig.clear()
        if not ok:
            self.lbl_res.configure(text=(an.error or "") if an else "", text_color=COLOR["mal"])
            self.g_opt.dibujar()
            return
        o = an.opt
        if o.estado == "OPTIMO":
            self.lbl_res.configure(text=f"Óptimo: {fmt(o.rpm_optima, 0)} RPM ({fmt(o.hz_optima, 1)} Hz) → {fmt(o.qo_optimo, 0)} BNPD" +
                                   ("" if o.completo else "   — INCOMPLETO"), text_color=COLOR["ok"] if o.completo else COLOR["aviso"])
        else:
            self.lbl_res.configure(text="SIN SOLUCIÓN SEGURA con los candados actuales", text_color=COLOR["mal"])
        for cl, w in self.sem_w.items():
            a = next((c for c in o.candados_actual if c.clave == cl), None)
            p = next((c for c in o.candados_optimo if c.clave == cl), None)
            for clave, c, rot in (("act", a, "Actual"), ("opt", p, "Óptimo")):
                if c is None:
                    w[clave].configure(text=f"{rot}: —", text_color=COLOR["gris"])
                    continue
                col, txt = SEMAFORO[c.semaforo]
                lim = f"/ {fmt(c.limite, 0)}" if c.evaluado else "(límite no cargado)"
                w[clave].configure(text=f"{rot}: {txt}  {fmt(c.valor, 0)} {lim} {c.unidad}", text_color=col)
            if a is not None and a.nota:
                w["nota"].configure(text=a.nota)
        self.tab_esc.llenar(an.barrido, nd=0)
        txt = ""
        r = o.referencia_pwf_empresa
        if r and "rpm" in r:
            txt = (f"Para la Pwf óptima de la empresa ({fmt(r['pwf_objetivo'], 0)} psi) se necesitarían ~{fmt(r['rpm'], 0)} RPM → {fmt(r['qo'], 0)} BNPD "
                   f"(PIP {fmt(r['pip'], 0)} psi). " + ("Violaría: " + ", ".join(r["candados_violados"]) if r["candados_violados"] else "No viola candados."))
        if o.mensajes:
            txt += "\n\n" + "\n".join(o.mensajes)
        self.txt_ref.configure(text=txt)
        cu = o.curva
        ax = self.g_opt.fig.add_subplot(111)
        if cu is not None and len(cu):
            ax.plot(cu["rpm"], cu["qo_bnpd"], color="#1565c0", lw=2, label="Qo (modelo)")
            if o.rpm_optima:
                ax.axvspan(cu["rpm"].min(), o.rpm_optima, color="#c8e6c9", alpha=.5, label="zona factible")
                ax.plot(o.rpm_optima, o.qo_optimo, "*", color="#c62828", ms=14, label="óptimo")
            ax.axvline(o.rpm_actual, color="grey", ls=":", label="RPM actual")
        ax.set_xlabel("RPM")
        ax.set_ylabel("Qo (BNPD)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        self.g_opt.dibujar()

    # =============================================================== BITÁCORA
    # =============================================================== SENSIBILIDAD
    def _tab_sens(self):
        t = self.tabs.tab("Sensibilidad")
        t.grid_columnconfigure(0, weight=3)
        t.grid_columnconfigure(1, weight=2)
        t.grid_rowconfigure(2, weight=1)
        c = ctk.CTkFrame(t, fg_color="transparent")
        c.grid(row=0, column=0, columnspan=2, sticky="ew", pady=2)
        ctk.CTkLabel(c, text="¿Qué variable que se puede cambiar en campo mueve más el Qo?  (cada una ±10 %, una a la vez)",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=6)
        BotonAyuda(c, self, "sensibilidad").pack(side="right", padx=4)
        ctk.CTkButton(c, text="Exportar Excel", width=120, fg_color=COLOR["gris"], command=self._exportar_sens).pack(side="right", padx=4)
        ctk.CTkButton(c, text="Calcular todos los pozos", width=170, command=self.sens_todos).pack(side="right", padx=4)
        ctk.CTkButton(c, text="Calcular este pozo", width=150, fg_color=COLOR["ok"], hover_color="#1b5e20", command=self.sens_pozo).pack(side="right", padx=4)
        self.seg_sens = ctk.CTkSegmentedButton(c, values=["Qo máximo seguro", "Qo actual"], command=lambda v: self._pintar_sens(self.sv.obtener(self.pozo) if self.pozo else None))
        self.seg_sens.set("Qo máximo seguro")
        self.seg_sens.pack(side="right", padx=10)
        self.lbl_sens = ctk.CTkLabel(t, text="", anchor="w", justify="left", wraplength=1150, font=ctk.CTkFont(size=12), text_color=COLOR["gris"])
        self.lbl_sens.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8)
        self.g_sens = Grafico(t, 6.5, 4.6)
        self.g_sens.grid(row=2, column=0, sticky="nsew", padx=4, pady=4)
        d = ctk.CTkFrame(t, fg_color="transparent")
        d.grid(row=2, column=1, sticky="nsew")
        d.grid_columnconfigure(0, weight=1)
        d.grid_rowconfigure((1, 3), weight=1)
        ctk.CTkLabel(d, text="Ranking de este pozo (efecto % en Qo)", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, sticky="w", padx=4)
        self.tab_sens = TablaTree(d, ["rank", "variable", "valor_bajo", "valor_alto", "qo_max_bajo", "qo_max_alto", "efecto_max_pct", "efecto_act_pct"],
                                  {"rank": 40, "variable": 260, "efecto_max_pct": 90, "efecto_act_pct": 90}, altura=9)
        self.tab_sens.grid(row=1, column=0, sticky="nsew", padx=4)
        ctk.CTkLabel(d, text="Ranking global (promedio de los pozos calculados)", font=ctk.CTkFont(weight="bold")).grid(row=2, column=0, sticky="w", padx=4, pady=(6, 0))
        self.tab_sens_g = TablaTree(d, ["rank", "variable", "grupo", "efecto_max_pct", "efecto_act_pct", "pozos"],
                                    {"rank": 40, "variable": 230, "grupo": 90, "pozos": 50}, altura=7)
        self.tab_sens_g.grid(row=3, column=0, sticky="nsew", padx=4)

    def sens_pozo(self):
        pz = self.pozo
        if not pz:
            return
        an = self.sv.obtener(pz)
        if an is None or an.estado != "OK":
            messagebox.showinfo("Falta calcular", f"{pz} no tiene un cálculo completo. Presione «Recalcular este pozo» primero.")
            return
        pm = self._pip_min_ui()
        self.trabajo(f"Sensibilidad de {pz}…", lambda ctx: self.sv.sensibilidad(pz, pm, ctx.progreso, ctx.cancelado), self._tras_sens,
                     ["Pozo"], None)

    def sens_todos(self):
        ids = [p for p in self.sv.pozos() if (self.sv.obtener(p) is not None and self.sv.obtener(p).estado == "OK")]
        if not ids:
            messagebox.showinfo("Falta calcular", "Ningún pozo tiene cálculo completo todavía. Use «Recalcular todos».")
            return
        pm = self._pip_min_ui()

        def fn(ctx):
            for i, pz in enumerate(ids):
                if ctx.cancelado():
                    break
                self.sv.sensibilidad(pz, pm, lambda a, b, txt, i=i, pz=pz: ctx.progreso(i + a / max(b, 1), len(ids), f"{pz}: {txt}"), ctx.cancelado)
                ctx.fila(dict(Pozo=f"{pz} listo"))
        self.trabajo(f"Sensibilidad de {len(ids)} pozos (~15 s por pozo)…", fn, self._tras_sens, ["Pozo"], None)

    def _tras_sens(self, res, err):
        if err:
            messagebox.showerror("Error en la sensibilidad", err)
        elif self.ultimo_cancelado:
            self.estado_txt("Sensibilidad cancelada: la tabla del último pozo puede estar incompleta.", COLOR["aviso"])
        else:
            self.estado_txt("Sensibilidad lista.", COLOR["ok"])
        self._pintar_sens(self.sv.obtener(self.pozo) if self.pozo else None)

    def _pintar_sens(self, an: Optional[Analisis]):
        res = self.sv.sens.get(self.pozo) if self.pozo else None
        g = ranking_global(list(self.sv.sens.values())) if self.sv.sens else None
        self.tab_sens_g.llenar(g, nd=1)
        if res is None or res.tabla is None or res.tabla.empty:
            self.g_sens.fig.clear()
            ax = self.g_sens.fig.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.5, "Sin sensibilidad calculada para este pozo.\nPresione «Calcular este pozo».", ha="center", va="center", fontsize=11)
            self.g_sens.dibujar()
            self.tab_sens.limpiar()
            self.lbl_sens.configure(text="Solo se incluyen variables que se pueden modificar en campo: variador (RPM, frecuencia máx., relación RPM/Hz), "
                                         "bomba (desplazamiento, Fc por desgaste, ΔP y torque máximos), cabezal (Pwh) y diluente (caudal, °API). "
                                         "Las del yacimiento y el fluido de formación no se pueden cambiar sin intervención y no se listan.")
            return
        metrica = "act" if self.seg_sens.get().startswith("Qo actual") else "max"
        dibujar_tornado(self.g_sens.fig, res, metrica)
        self.g_sens.dibujar()
        self.tab_sens.llenar(res.tabla, nd=1)
        pend = " ⚠ calculada con datos anteriores: recalcule la sensibilidad." if getattr(res, "version_datos", None) not in (None, self.sv.version_datos) else ""
        self.lbl_sens.configure(text=f"{self.pozo}: Qo actual {fmt(res.qo_act_base, 0)} BNPD · Qo máx. seguro {fmt(res.qo_max_base, 0)} BNPD "
                                     f"(limitante: {res.limitante_base or '—'}). Un efecto de 0 significa que esa variable no mueve el candado que hoy limita el Qo." + pend,
                                text_color=COLOR["aviso"] if pend else COLOR["gris"])

    def _exportar_sens(self):
        if not self.sv.sens:
            messagebox.showinfo("Sin datos", "Calcule la sensibilidad primero.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")], initialfile="sensibilidades.xlsx")
        if not ruta:
            return
        try:
            with pd.ExcelWriter(ruta) as w:
                g = ranking_global(list(self.sv.sens.values()))
                g.to_excel(w, sheet_name="Ranking global", index=False)
                for pz, r in self.sv.sens.items():
                    r.tabla.to_excel(w, sheet_name=pz[:31], index=False)
            self.estado_txt(f"Sensibilidades guardadas en {ruta}", COLOR["ok"])
        except Exception as e:
            messagebox.showerror("No se pudo guardar", str(e))

    def _tab_bitacora(self):
        t = self.tabs.tab("Bitácora")
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(1, weight=1)
        c = ctk.CTkFrame(t, fg_color="transparent")
        c.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(c, text="Nivel mínimo:").pack(side="left", padx=4)
        self.om_nivel = ctk.CTkOptionMenu(c, values=["INFO", "DECISION", "AVISO", "ALERTA", "ERROR"], width=110, command=lambda v: self._log_recargar())
        self.om_nivel.pack(side="left")
        self.sw_pozo = ctk.CTkSwitch(c, text="Solo pozo seleccionado", command=self._log_recargar)
        self.sw_pozo.pack(side="left", padx=12)
        ctk.CTkButton(c, text="Exportar .txt", width=120, command=self._log_exportar).pack(side="left", padx=4)
        BotonAyuda(c, self, "bitacora").pack(side="right", padx=6)
        self.log = ctk.CTkTextbox(t, wrap="none", font=ctk.CTkFont(family="Consolas", size=12))
        self.log.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        for n, col in COLOR_NIVEL_LOG.items():
            self.log.tag_config(n, foreground=col)
        self._log_recargar()

    def _log_pasa(self, e: EntradaBitacora) -> bool:
        orden = ("INFO", "DECISION", "AVISO", "ALERTA", "ERROR")
        if orden.index(e.nivel) < orden.index(self.om_nivel.get()):
            return False
        if self.sw_pozo.get() and self.pozo and e.id_pozo not in (self.pozo, None):
            return False
        return True

    def _log_agregar(self, e: EntradaBitacora):
        if self._log_pasa(e):
            self.log.configure(state="normal")
            self.log.insert("end", e.a_linea() + "\n", e.nivel)
            self.log.see("end")

    def _log_recargar(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        for e in self.bit.entradas():
            if self._log_pasa(e):
                self.log.insert("end", e.a_linea() + "\n", e.nivel)
        self.log.see("end")

    def _log_exportar(self):
        r = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="bitacora_tecnica.txt", filetypes=[("Texto", "*.txt")])
        if r:
            self.bit.exportar_txt(r, self.pozo if self.sw_pozo.get() else None, None, self.om_nivel.get())
            messagebox.showinfo("Bitácora", f"Guardada en:\n{r}")

    # =============================================================== CONFIGURACIÓN
    def _tab_config(self):
        t = self.tabs.tab("Configuración")
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(1, weight=1)
        c = ctk.CTkFrame(t, fg_color="transparent")
        c.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(c, text="Parámetros del modelo. Cambie un valor y pulse Guardar; se aplica en el siguiente cálculo. "
                     "Los marcados SIN VERIFICAR requieren validación.", text_color=COLOR["gris"], wraplength=1000, justify="left").pack(side="left", padx=6)
        BotonAyuda(c, self, "config").pack(side="right", padx=6)
        sc = ctk.CTkScrollableFrame(t, fg_color=COLOR["fondo"])
        sc.grid(row=1, column=0, sticky="nsew")
        sc.grid_columnconfigure(3, weight=1)
        self.cfg_w: Dict[str, Any] = {}
        grupo = None
        r = 0
        for it in self.sv.items_config():
            if it["grupo"] != grupo:
                grupo = it["grupo"]
                ctk.CTkLabel(sc, text=grupo, font=ctk.CTkFont(size=14, weight="bold"), text_color=COLOR["info"]).grid(row=r, column=0, columnspan=4, sticky="w", pady=(10, 2))
                r += 1
            ctk.CTkLabel(sc, text=it["clave"], width=230, anchor="w", font=ctk.CTkFont(weight="bold")).grid(row=r, column=0, sticky="w", padx=4)
            e = ctk.CTkEntry(sc, width=130)
            e.insert(0, str(it["valor"]))
            e.grid(row=r, column=1, padx=4, pady=2)
            ctk.CTkLabel(sc, text=f"defecto: {it['defecto']}", width=150, anchor="w", text_color=COLOR["gris"]).grid(row=r, column=2, padx=4)
            ctk.CTkLabel(sc, text=it["desc"], anchor="w", justify="left", wraplength=700, font=ctk.CTkFont(size=11)).grid(row=r, column=3, sticky="w", padx=4)
            self.cfg_w[it["clave"]] = (e, it["defecto"])
            r += 1
        fila = ctk.CTkFrame(t, fg_color="transparent")
        fila.grid(row=2, column=0, sticky="w", pady=6)
        ctk.CTkButton(fila, text="Guardar parámetros y recalcular", width=240, fg_color=COLOR["ok"], hover_color="#1b5e20", command=self._guardar_config).pack(side="left", padx=6)
        ctk.CTkButton(fila, text="Restablecer valores por defecto", width=230, fg_color=COLOR["gris"], hover_color="#424242", command=self._restablecer_config).pack(side="left", padx=6)
        self.lbl_cfg = ctk.CTkLabel(fila, text="")
        self.lbl_cfg.pack(side="left", padx=10)

    def _guardar_config(self):
        errores, cambios = [], 0
        for k, (e, defecto) in self.cfg_w.items():
            nuevo = e.get().strip()
            actual = self.sv.db.get_config(k) if k in CONFIG_DEFECTO else cfg(self.sv.db, k)
            if nuevo == str(actual):
                continue
            msg = self.sv.guardar_config(k, nuevo)
            if msg:
                errores.append(f"{k}: {msg}")
            else:
                cambios += 1
                self.bit.decision(MOD, f"Parámetro {k} cambiado de {actual} a {nuevo}")
        self.lbl_cfg.configure(text=(f"{cambios} parámetro(s) guardado(s). " if cambios else "Sin cambios. ") + ("; ".join(errores) if errores else ""),
                               text_color=COLOR["mal"] if errores else COLOR["ok"])
        if cambios:
            self.marcar_desactualizado("la configuración")

    def _restablecer_config(self):
        if messagebox.askyesno("Restablecer", "¿Volver todos los parámetros a su valor por defecto?"):
            for k, (e, defecto) in self.cfg_w.items():
                e.delete(0, "end")
                e.insert(0, str(defecto))
            self._guardar_config()
