# -*- coding: utf-8 -*-
"""
base_datos.py
=============
Capa de persistencia SQLite ('nodal_bcp.db') del Optimizador Nodal BCP
(extra-heavy oil field).

Contenido
---------
1. Utilidades de parseo numérico/fecha (formato venezolano: 1.371 -> 1371.0 ; 2,83 -> 2.83).
2. ESPECIFICACIÓN DE CAMPOS MANUALES (catálogo de bombas, geometría/yacimiento,
   fluidos, PVT de laboratorio): etiqueta, unidad, tipo, rango válido, ejemplo y ayuda.
   La GUI (Bloque 3) construye sus formularios a partir de esta especificación y la
   plantilla Excel se genera de ella; así formato y validación son únicos.
3. Esquema relacional (tablas) y la clase `BaseDatos` (CRUD, upsert, configuración,
   bitácora, PVT de laboratorio, campos faltantes por módulo de cálculo).
4. Semillas: ninguna (los datos de laboratorio son confidenciales; ver generar_datos_demo.py)
   quedan precargados como PVT heredable por arena (Nivel 2 del motor PVT).

Convenciones de unidades (campo petrolero): psi/psia, °F, ft, md, bbl, scf/STB, cP.
Las fechas se guardan como texto ISO 'YYYY-MM-DD'.

Dependencias: sqlite3 (estándar), pandas, numpy.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from auditoria_log import Bitacora, obtener_bitacora

NOMBRE_DB = "nodal_bcp.db"
RUTA_DB_DEFECTO = Path(__file__).resolve().parent / NOMBRE_DB

# =====================================================================================
# 1. UTILIDADES DE PARSEO (formato numérico venezolano)
# =====================================================================================
_VALORES_NULOS = {
    "", "-", "--", "—", "–", "N/A", "NA", "N.A.", "NAN", "NONE", "NULL", "X", "S/D",
    "SD", "SIN DATO", "#N/A", "#DIV/0!", "#REF!", "#VALUE!", "#NAME?", "#NUM!",
}
_RE_PUNTO_MILES = re.compile(r"^[+-]?[1-9]\d{0,2}\.\d{3}$")   # '1.371' (no '0.589')


def parsear_numero(valor: Any, miles_punto: bool = False) -> float:
    """
    Convierte celdas de Excel a float, tolerando el formato venezolano.

    - Números nativos: se devuelven tal cual (NaN/inf -> NaN).
    - '-', vacío, 'SIN PIP VALIDA', '#N/A', texto con letras -> NaN.
    - '2,83' -> 2.83 ; '1.234,56' -> 1234.56 ; '1,234.56' -> 1234.56 ; '59%' -> 59.0
    - '1.371' es AMBIGUO (¿1371 o 1.371?): se interpreta como miles SOLO si
      `miles_punto=True` (columnas de profundidades, acumulados, etc.); en otro caso
      como decimal. '0.589' siempre es decimal.
    """
    if valor is None:
        return np.nan
    if isinstance(valor, (bool, np.bool_)):
        return np.nan
    if isinstance(valor, (int, float, np.integer, np.floating)):
        v = float(valor)
        return v if np.isfinite(v) else np.nan
    if isinstance(valor, (datetime, date, pd.Timestamp)):
        return np.nan
    s = str(valor).strip().replace(" ", " ")
    if s.upper() in _VALORES_NULOS:
        return np.nan
    s = s.replace(" ", "").rstrip("%")
    if re.search(r"[A-DF-Za-df-z]", s):          # letras (salvo notación científica e/E)
        return np.nan
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):          # 1.234,56  (venezolano)
            s = s.replace(".", "").replace(",", ".")
        else:                                    # 1,234.56  (anglosajón)
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", "") if s.count(",") > 1 else s.replace(",", ".")
    elif "." in s:
        if s.count(".") > 1:                     # 1.234.567
            s = s.replace(".", "")
        elif miles_punto and _RE_PUNTO_MILES.match(s):
            s = s.replace(".", "")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def parsear_fecha(valor: Any) -> pd.Timestamp:
    """Convierte datetime / texto dd/mm/aaaa / serial de Excel a Timestamp (NaT si falla)."""
    if valor is None:
        return pd.NaT
    if isinstance(valor, pd.Timestamp):
        return valor.normalize() if not pd.isna(valor) else pd.NaT
    if isinstance(valor, (datetime, date)):
        return pd.Timestamp(valor).normalize()
    if isinstance(valor, (int, float, np.integer, np.floating)):
        v = float(valor)
        if np.isfinite(v) and 20000 < v < 80000:           # serial Excel (1954-2118)
            return (pd.Timestamp("1899-12-30") + pd.to_timedelta(v, unit="D")).normalize()
        return pd.NaT
    s = str(valor).strip()
    if s.upper() in _VALORES_NULOS:
        return pd.NaT
    try:
        return pd.to_datetime(s, dayfirst=True, errors="coerce").normalize()
    except Exception:
        return pd.NaT


def fecha_iso(valor: Any) -> Optional[str]:
    """Timestamp/datetime/str -> 'YYYY-MM-DD' (o None)."""
    t = parsear_fecha(valor)
    return None if pd.isna(t) else t.strftime("%Y-%m-%d")


# =====================================================================================
# 2. ESPECIFICACIÓN DE CAMPOS MANUALES (formato, unidad, rango, ayuda)
# =====================================================================================
@dataclass(frozen=True)
class CampoSpec:
    """Describe un campo que el ingeniero introduce manualmente (GUI o plantilla Excel)."""
    clave: str                    # nombre de columna en SQLite / en la plantilla Excel
    etiqueta: str                 # texto que verá el usuario
    unidad: str                   # '' si no aplica
    tipo: str                     # 'float' | 'texto' | 'opcion'
    requerido: str = "OPCIONAL"   # 'OBLIGATORIO' | 'RECOMENDADO' | 'OPCIONAL'
    minimo: Optional[float] = None
    maximo: Optional[float] = None
    opciones: Tuple[str, ...] = ()
    defecto: Any = None           # valor si se deja vacío (None = no hay)
    ejemplo: str = ""
    ayuda: str = ""
    modulo: str = ""              # módulo de cálculo que lo necesita: PVT | IPR | VLP | BOMBA
    miles_punto: bool = False     # '1.371' = 1371 (profundidades, permeabilidades...)
    es_clave: bool = False        # forma parte de la clave primaria de la entidad

    @property
    def formato(self) -> str:
        """Descripción del formato esperado (para tooltips y plantilla)."""
        if self.tipo == "float":
            rango = ""
            if self.minimo is not None or self.maximo is not None:
                rango = f", rango {self.minimo:g} a {self.maximo:g}"
            return f"número{(' en ' + self.unidad) if self.unidad else ''}{rango}"
        if self.tipo == "opcion":
            return "una de: " + " / ".join(self.opciones)
        return "texto"


@dataclass(frozen=True)
class EntidadSpec:
    nombre: str
    titulo: str
    tabla: str
    claves: Tuple[str, ...]
    campos: Tuple[CampoSpec, ...]

    def campo(self, clave: str) -> CampoSpec:
        for c in self.campos:
            if c.clave == clave:
                return c
        raise KeyError(clave)


def _F(clave, etiqueta, unidad, requerido="OPCIONAL", minimo=None, maximo=None,
       defecto=None, ejemplo="", ayuda="", modulo="", miles_punto=False):
    return CampoSpec(clave, etiqueta, unidad, "float", requerido, minimo, maximo, (),
                     defecto, ejemplo, ayuda, modulo, miles_punto)


def _T(clave, etiqueta, requerido="OPCIONAL", ejemplo="", ayuda="", modulo="", es_clave=False):
    return CampoSpec(clave, etiqueta, "", "texto", requerido, None, None, (), None,
                     ejemplo, ayuda, modulo, False, es_clave)


def _O(clave, etiqueta, opciones, requerido="OPCIONAL", defecto=None, ejemplo="",
       ayuda="", modulo=""):
    return CampoSpec(clave, etiqueta, "", "opcion", requerido, None, None, tuple(opciones),
                     defecto, ejemplo, ayuda, modulo)


_ID_POZO = CampoSpec("id_pozo", "Pozo", "", "texto", "OBLIGATORIO", ejemplo="XX2-05",
                     ayuda="Nombre corto del pozo, formato XX2-05 (mayúsculas, guion, 2 dígitos).",
                     es_clave=True)

GRADOS_CABILLA = ("C", "D", "K", "KD", "HL", "EL", "FG", "OTRO")
ARENAS_CONOCIDAS = ("Oligoceno", "Arenas Basales", "Otra")

ENTIDADES: Dict[str, EntidadSpec] = {
    # ------------------------------------------------------------------ BOMBAS
    "catalogo_bomba": EntidadSpec(
        "catalogo_bomba", "Catálogo de bombas BCP (ficha técnica del fabricante)",
        "catalogo_bombas", ("marca", "modelo"), (
            _T("marca", "Marca", "OBLIGATORIO", "BAOFENG", "Tal como aparece en REPORTE (columna MARCA).", "BOMBA", True),
            _T("modelo", "Modelo", "OBLIGATORIO", "35K1800", "Tal como aparece en REPORTE (columna MODELO).", "BOMBA", True),
            _F("desplazamiento_bpd_rpm", "Desplazamiento nominal", "bbl/d por RPM", "OBLIGATORIO", 0.05, 30,
               None, "2.2", "Barriles/día que desplaza por cada RPM (a ΔP=0). Es la 'CAP BCP' del REPORTE. "
               "Se precarga desde REPORTE; verifíquelo contra la ficha.", "BOMBA"),
            _F("desplazamiento_cc_rev", "Desplazamiento por revolución", "cm³/rev", "OPCIONAL", 10, 5000,
               None, "243", "Si lo deja vacío se calcula: bbl/d/RPM × 158 987.3 / 1440 = × 110.4.", "BOMBA"),
            _F("delta_p_max_psi", "ΔP máximo admisible del estator", "psi", "OBLIGATORIO", 100, 5000,
               None, "1800", "Presión diferencial máxima (descarga − succión) de la ficha. Suele coincidir "
               "con METROS de levantamiento del modelo, no psi (35K1800 → 1800 m ≈ 2600 psi, ×1.42 psi/m); use el ΔP de la ficha si lo da.",
               "BOMBA", True),
            _F("torque_max_bomba_ftlb", "Torque máximo de la bomba", "ft·lb", "RECOMENDADO", 100, 20000,
               None, "1500", "Torque máximo en el eje de la bomba según ficha.", "BOMBA", True),
            _F("rpm_min", "RPM mínima recomendada", "RPM", "OPCIONAL", 10, 500, None, "80", "", "BOMBA"),
            _F("rpm_max", "RPM máxima recomendada", "RPM", "RECOMENDADO", 50, 800, None, "350",
               "Límite mecánico/elastómero. Si falta se usa el rango del VFD.", "BOMBA"),
            _F("eficiencia_nueva_frac", "Eficiencia volumétrica de bomba nueva", "fracción 0-1", "OPCIONAL",
               0.3, 1.0, None, "0.88", "Se usa como Fc inicial en bombas recién instaladas sin prueba. "
               "Si falta: 'fc_bomba_nueva' de la configuración (0.875).", "BOMBA"),
            _T("notas", "Notas / fuente", "OPCIONAL", "Ficha Baofeng 2025, pág. 3"),
        )),
    # ------------------------------------------------------- GEOMETRÍA Y YACIMIENTO
    "geometria_pozo": EntidadSpec(
        "geometria_pozo", "Geometría del pozo y datos de yacimiento",
        "geometria_pozo", ("id_pozo",), (
            _ID_POZO,
            _F("tyac_f", "Temperatura de yacimiento", "°F", "OBLIGATORIO", 80, 300, None, "115",
               "Reservoir temperature of the sand (°F).", "PVT"),
            _F("tcabezal_f", "Temperatura en cabezal / línea", "°F", "OBLIGATORIO", 60, 200, None, "88",
               "Se precarga con 'T. En línea (°F)' del REPORTE. Define el perfil térmico lineal Tyac→Tcabezal.", "VLP"),
            _F("presion_estatica_psi", "Presión estática (P*)", "psi", "OBLIGATORIO", 50, 6000, None, "556",
               "Se precarga con 'P* (lpc)' del Cierre mensual.", "IPR"),
            _F("longitud_horizontal_ft", "Longitud horizontal completada (L)", "ft", "OBLIGATORIO", 100, 15000,
               None, "3500", "Tramo productor, ventana abierta. Entra en Joshi (1988).", "IPR", True),
            _F("espesor_neto_ft", "Espesor de arena neta (h)", "ft", "OBLIGATORIO", 3, 500, None, "45",
               "Espesor neto petrolífero. Entra en Joshi (1988).", "IPR"),
            _F("kh_md", "Permeabilidad horizontal (Kh)", "md", "OBLIGATORIO", 10, 100000, None, "3500",
               "Permeabilidad horizontal efectiva. Admite 1.500 o 1500.", "IPR", True),
            _F("kv_md", "Permeabilidad vertical (Kv)", "md", "OBLIGATORIO", 1, 100000, None, "1200",
               "Si solo conoce la relación Kv/Kh, ingrese Kh × relación.", "IPR", True),
            _F("tvd_arena_ft", "Profundidad vertical verdadera de la arena (TVD)", "ft", "OBLIGATORIO", 500, 15000,
               None, "1650", "TVD a la cota media de la sección horizontal.", "IPR", True),
            _F("md_arena_ft", "Profundidad medida de la arena (MD)", "ft", "RECOMENDADO", 500, 30000,
               None, "4900", "", "IPR", True),
            _F("tvd_bomba_ft", "Profundidad vertical de la bomba (TVD)", "ft", "OBLIGATORIO", 300, 15000, None,
               "1371", "Se precarga con 'PROF BB (TVD)' del REPORTE. Define la columna hidrostática.", "VLP", True),
            _F("md_bomba_ft", "Profundidad medida de la bomba (MD)", "ft", "OBLIGATORIO", 300, 30000, None,
               "1480", "Necesaria para la longitud de fricción en el tubing.", "VLP", True),
            _F("diametro_interno_tubing_in", "Diámetro INTERNO de la tubería de producción", "in", "OBLIGATORIO",
               1.5, 8, None, "3.958", "ID, no OD. Referencia: tubing 3½\" ≈ 2.992 in ; 4½\" ≈ 3.958 in.", "VLP"),
            _F("diametro_cabilla_in", "Diámetro de la sarta de cabillas", "in", "OBLIGATORIO", 0.5, 2.0, None,
               "1.0", "Entra en la fricción anular (cabillas rotando) y en el torque admisible.", "VLP"),
            _O("grado_cabilla", "Grado API de la cabilla", GRADOS_CABILLA, "RECOMENDADO", None, "D",
               "Con diámetro y grado se estima el torque máximo si no se conoce.", "VLP"),
            _F("torque_max_cabilla_ftlb", "Torque máximo de la sarta de cabillas", "ft·lb", "RECOMENDADO", 100,
               20000, None, "1800", "Límite de la restricción de torque del optimizador.", "BOMBA"),
        )),
    # ----------------------------------------------------------------- FLUIDOS
    "fluidos_pozo": EntidadSpec(
        "fluidos_pozo", "Fluidos del pozo (crudo, gas, agua, diluente)",
        "fluidos_pozo", ("id_pozo",), (
            _ID_POZO,
            _F("api_crudo", "°API del crudo SIN diluente (a 60 °F)", "°API", "OBLIGATORIO", 5, 20, None, "8.1",
               "Gravedad del crudo extrapesado puro (típico 8-10 °API). NO use el °API del VOX Analyzer "
               "(≈16 °API) porque es de la mezcla con diluente. Si lo deja vacío se hereda del PVT de la arena.",
               "PVT"),
            _F("sgg", "Gravedad específica del gas", "aire = 1", "RECOMENDADO", 0.5, 1.2, None, "0.60",
               "Gas XHO rico en metano (0.55-0.65). Si falta se usa 'sgg_defecto' (0.64 default) y se avisa.", "PVT"),
            _F("sgw", "Gravedad específica del agua", "agua = 1", "OPCIONAL", 1.0, 1.25, None, "1.01",
               "Si falta se usa 'sgw_defecto' (1.01).", "VLP"),
            _F("salinidad_ppm", "Salinidad del agua de formación", "ppm", "OPCIONAL", 0, 300000, None, "12.000",
               "Admite 12.000 o 12000.", "VLP", True),
            _F("api_diluente", "°API del diluente", "°API", "RECOMENDADO", 20, 70, None, "42",
               "Obligatorio si el pozo inyecta diluente. Se puede estimar con balance volumétrico (VOX).", "PVT"),
            _F("caudal_diluente_bpd", "Caudal de diluente inyectado", "bbl/d", "OPCIONAL", 0, 5000, None, "52",
               "Se precarga con BDNPD de la última prueba VOX.", "PVT", True),
            _O("punto_inyeccion_diluente", "Punto de inyección del diluente", ("SUPERFICIE", "FONDO", "NINGUNO"),
               "RECOMENDADO", None, "SUPERFICIE",
               "FONDO: el diluente reduce la viscosidad en el tubing y en la bomba. SUPERFICIE: solo aguas abajo del cabezal.",
               "VLP"),
            _F("visc_diluente_cp", "Viscosidad del diluente", "cP", "OPCIONAL", 0.1, 100, None, "2.5",
               "Si falta se estima con correlación de crudo muerto (Beggs-Robinson) a la T de referencia.", "PVT"),
            _F("temp_visc_diluente_f", "Temperatura de esa viscosidad", "°F", "OPCIONAL", 50, 300, 100.0, "100",
               "", "PVT"),
        )),
    # --------------------------------------------------------- PVT DE LABORATORIO
    "pvt_lab": EntidadSpec(
        "pvt_lab", "Muestra PVT de laboratorio (cabecera)", "pvt_laboratorio", ("id_muestra",), (
            _T("id_muestra", "Identificador de la muestra", "OBLIGATORIO", "DEMO-A", "Normalmente el pozo muestreado.", "PVT", True),
            _T("pozo_origen", "Pozo muestreado", "OBLIGATORIO", "DEMO-A", "Si coincide con un pozo del estudio, ese pozo usa Nivel 1.", "PVT"),
            _O("arena", "Arena productora", ARENAS_CONOCIDAS, "OBLIGATORIO", None, "Arenas Basales",
               "Debe coincidir con la columna ARENA del Cierre para poder heredarse (Nivel 2).", "PVT"),
            _T("macolla", "Macolla / clúster", "OPCIONAL", "DM-1"),
            _F("api60", "°API a 60 °F", "°API", "OBLIGATORIO", 5, 25, None, "7.9", "", "PVT"),
            _F("rs_flash_pcn_bn", "Rs (liberación flash 1 etapa)", "scf/STB", "OBLIGATORIO", 1, 600, None, "41.8", "", "PVT"),
            _F("pb_psia", "Presión de burbuja", "psia", "OBLIGATORIO", 14.7, 4000, None, "417", "", "PVT"),
            _F("tyac_f", "Temperatura de yacimiento del ensayo", "°F", "OBLIGATORIO", 80, 300, None, "110", "", "PVT"),
            _F("bo_pb", "Bo a Pb", "bbl/STB", "OBLIGATORIO", 1.0, 1.5, None, "1.0306", "", "PVT"),
            _F("rho_pb_gcc", "Densidad a Pb", "g/cm³", "RECOMENDADO", 0.8, 1.1, None, "0.9896", "", "PVT"),
            _F("sgg", "Gravedad específica del gas", "aire = 1", "OPCIONAL", 0.5, 1.2, None, "0.60",
               "Lab reports may not include it; si falta se usa el valor por defecto.", "PVT"),
            _T("informe", "Informe / referencia", "OPCIONAL", "LAB-REPORT-001"),
            _T("fecha_muestra", "Fecha de toma de muestra (dd/mm/aaaa)", "OPCIONAL", "19/09/2024"),
        )),
}

# Módulos de cálculo y qué entidad/campos exige cada uno (para `campos_faltantes`)
MODULOS = ("PVT", "IPR", "VLP", "BOMBA")


# =====================================================================================
# 3. ESQUEMA RELACIONAL
# =====================================================================================
def _cols(*pares: str) -> List[Tuple[str, str]]:
    """'nombre:TIPO' -> [(nombre, TIPO)]"""
    out = []
    for p in pares:
        n, t = p.split(":")
        out.append((n, t))
    return out


ESQUEMA_TABLAS: Dict[str, Dict[str, Any]] = {
    "pozos": dict(pk=("id_pozo",), cols=_cols(
        "id_pozo:TEXT", "codigo_oficial:TEXT", "arena:TEXT", "macolla:TEXT",
        "estado:TEXT", "notas:TEXT", "actualizado:TEXT")),
    "reporte_estado": dict(pk=("id_pozo", "fecha_reporte"), cols=_cols(
        "id_pozo:TEXT", "fecha_reporte:TEXT", "codigo_oficial:TEXT", "p_yac_psi:REAL", "pwf_optima_psi:REAL",
        "pot_bnpd:REAL", "marca:TEXT", "modelo:TEXT", "cap_bcp_bpd_rpm:REAL", "efic_frac:REAL",
        "fecha_activacion:TEXT", "run_day:REAL", "separador_gas:TEXT", "tipo_completacion:TEXT",
        "condicion:TEXT", "categoria:REAL", "rpm_operacion:REAL", "rpm_actual:REAL", "torque_lbft:REAL",
        "amp:REAL", "estatus:TEXT", "fecha_ult_pip:TEXT", "pip_sensor_psi:REAL", "p_descarga_psi:REAL",
        "temp_sensor_f:REAL", "pip_vs_popt:TEXT", "p_cabezal_psi:REAL", "t_linea_f:REAL",
        "prod_disponible_bnpd:REAL", "pba_actual_bnpd:REAL", "diferida_bnpd:REAL", "prof_bb_tvd_ft:REAL",
        "fecha_ult_rg:TEXT", "nf_pies:REAL", "pct_liq:REAL", "sum_pies_tvd:REAL", "pip_nivel_psi:REAL",
        "rpm_nivel:REAL", "bsw_pct:REAL", "comentarios:TEXT")),
    "cierre_mensual": dict(pk=("id_pozo", "fecha_corte"), cols=_cols(
        "id_pozo:TEXT", "fecha_corte:TEXT", "codigo_oficial:TEXT", "arena:TEXT", "delta_pd_py:REAL",
        "qo_disp_bpd:REAL", "qw_disp_bapd:REAL", "qg_disp_mpcn:REAL", "qo_pot_bpd:REAL", "qw_pot_bapd:REAL",
        "qg_pot_mpcn:REAL", "q_bruto:REAL", "qo_max_bpd:REAL", "ip_bpd_psi:REAL", "ays_pct:REAL",
        "rgp_pcn_bn:REAL", "delta_p_psi:REAL", "p_opt_psi:REAL", "pip_psi:REAL", "p_estatica_psi:REAL",
        "acum_np_bls:REAL", "acum_wp_bls:REAL", "acum_gp_mscf:REAL", "categoria:REAL", "rpm:REAL",
        "desp_bpd_rpm:REAL", "efic_bcp_frac:REAL", "tipo_prueba:TEXT", "fecha_prueba:TEXT",
        "sensor:TEXT", "nivel:TEXT", "comentario:TEXT")),
    "bombas_instaladas": dict(pk=("id_bomba",), cols=_cols(
        "id_bomba:TEXT", "id_pozo:TEXT", "marca:TEXT", "modelo:TEXT", "cap_bcp_bpd_rpm:REAL",
        "fecha_activacion:TEXT", "fecha_retiro:TEXT", "estado:TEXT", "fuente:TEXT")),
    "pruebas_pozo": dict(pk=("id_prueba",), cols=_cols(
        "id_prueba:TEXT", "id_pozo:TEXT", "fecha:TEXT", "fuente:TEXT", "es_estimada:INTEGER",
        "nro_prueba:REAL", "duracion_h:REAL", "rpm:REAL", "torque_lbft:REAL", "amp:REAL", "qt_bpd:REAL",
        "qb_bpd:REAL", "qo_bnpd:REAL", "qdil_bdnpd:REAL", "qw_bapd:REAL", "qg_mpcn:REAL", "rgp_pcn_bn:REAL",
        "bsw_pct:REAL", "api_mezcla:REAL", "p_cabezal_psi:REAL", "p_casing_psi:REAL", "temp_f:REAL",
        "pip_psi:REAL", "fecha_pip:TEXT", "efic_bcp_frac:REAL", "validacion:TEXT", "potencial_bpd:REAL",
        "comentarios:TEXT", "bomba_cap_bpd_rpm:REAL", "bomba_estado:TEXT", "valida_para_fc_actual:INTEGER")),
    "sensor_fondo": dict(pk=("id_pozo", "fecha"), cols=_cols(
        "id_pozo:TEXT", "fecha:TEXT", "pip_psi:REAL", "pd_psi:REAL", "temp_f:REAL", "rpm:REAL", "amp:REAL")),
    "pvt_laboratorio": dict(pk=("id_muestra",), cols=_cols(
        "id_muestra:TEXT", "pozo_origen:TEXT", "arena:TEXT", "macolla:TEXT", "api60:REAL",
        "rs_flash_pcn_bn:REAL", "pb_psia:REAL", "tyac_f:REAL", "bo_pb:REAL", "rho_pb_gcc:REAL", "sgg:REAL",
        "informe:TEXT", "fecha_muestra:TEXT", "origen:TEXT", "actualizado:TEXT")),
    "pvt_lab_puntos": dict(pk=("id",), autoinc=True, cols=_cols(
        "id:INTEGER", "id_muestra:TEXT", "tipo:TEXT", "temp_f:REAL", "presion_psi:REAL", "visc_cp:REAL",
        "vol_rel:REAL", "funcion_y:REAL", "densidad_gcc:REAL", "co_1_psi:REAL")),
    "calibracion_fc": dict(pk=("id",), autoinc=True, cols=_cols(
        "id:INTEGER", "id_pozo:TEXT", "fecha:TEXT", "tipo:TEXT", "fc:REAL", "skin:REAL", "eap_pct:REAL",
        "n_datos:INTEGER", "bomba_modelo:TEXT", "estado:TEXT", "detalle_json:TEXT", "creado:TEXT")),
    "optimizacion_rpm": dict(pk=("id",), autoinc=True, cols=_cols(
        "id:INTEGER", "id_pozo:TEXT", "fecha_calculo:TEXT", "rpm_actual:REAL", "rpm_optima:REAL",
        "qo_actual:REAL", "qo_optimo:REAL", "delta_qo:REAL", "pip_psi:REAL", "pwf_psi:REAL",
        "torque_ftlb:REAL", "delta_p_psi:REAL", "restricciones_json:TEXT", "creado:TEXT")),
    "bitacora": dict(pk=("id",), autoinc=True, cols=_cols(
        "id:INTEGER", "fecha_hora:TEXT", "modulo:TEXT", "nivel:TEXT", "id_pozo:TEXT", "mensaje:TEXT",
        "detalle:TEXT")),
    "config": dict(pk=("clave",), cols=_cols("clave:TEXT", "valor:TEXT")),
}

# Parámetros de configuración (editables en la GUI). (valor por defecto, descripción)
CONFIG_DEFECTO: Dict[str, Tuple[Any, str]] = {
    "pip_min_psi": (0.0, "PIP mínima exigida en la succión de la bomba (psi). 0 = sin mínimo operativo (solo se exige PIP ≥ 0, es decir que el "
                         "yacimiento aporte lo que la bomba pide). El valor 400 venía de una tesis, no de una norma de la empresa."),
    "freq_min_hz": (15.0, "Frecuencia mínima segura del VFD (Hz)."),
    "freq_max_hz": (60.0, "Frecuencia máxima segura del VFD (Hz)."),
    "rpm_por_hz": (5.83, "RPM de la bomba por Hz del VFD (15-60 Hz ≈ 87-350 RPM). Depende de la caja reductora: VERIFICAR."),
    "rpm_min_vfd": (80.0, "RPM mínima de operación (respaldo si la bomba no la define)."),
    "rpm_max_vfd": (350.0, "RPM máxima de operación (respaldo si la bomba no la define)."),
    "fc_bomba_nueva": (0.875, "Fc inicial para bombas recién instaladas sin prueba física (0.85-0.90)."),
    "eap_objetivo_fc_pct": (5.0, "EAP máximo exigido a la calibración de Fc (%)."),
    "sgg_defecto": (0.64, "Gravedad específica del gas si el pozo no la tiene (0.64 default, ~90 % CH4 con N2 y CO2)."),
    "sgw_defecto": (1.01, "Gravedad específica del agua por defecto."),
    "api_defecto": (9.0, "°API por defecto SOLO en Nivel 3 si no hay ni dato del pozo ni lab de la arena."),
    "pvt_nivel3_modo": ("SATURADO_P_ESTATICA", "Nivel 3: SATURADO_P_ESTATICA (Pb≈P*) o RGP_LIMITADA (Rs=min(RGP,110))."),
    "visc_t_max_ventana_f": (160.0, "Ventana operativa (°F) para evaluar el EAP de viscosidad: el campo opera a 85-135 °F."),
    "eap_pobre_pct": (25.0, "Si la mejor correlación supera este EAP se marca representatividad POBRE."),
}


# =====================================================================================
# 4. SEMILLAS DE PVT DE LABORATORIO (vacías en la versión pública)
# =====================================================================================
# (clave, valor por defecto anterior, valor por defecto nuevo)
CONFIG_MIGRACIONES = [("pip_min_psi", 400.0, 0.0), ("pip_min_psi", "400", 0.0), ("sgg_defecto", 0.58, 0.64)]

_PRES_VIVO = (3000, 2700, 2400, 2100, 1800, 1500, 1200, 900, 750)
_TEMP_VIVO = (130, 150, 170, 200, 250)

PVT_SEMILLA: List[Dict[str, Any]] = []   # kept for API compatibility: no lab data is shipped
# Synthetic, clearly fictitious demo samples are produced by `generar_datos_demo.py`.


def _puntos_desde_semilla(s: Dict[str, Any]) -> pd.DataFrame:
    """Expande la estructura de una semilla a la tabla `pvt_lab_puntos`."""
    idm = s["cab"]["id_muestra"]
    filas: List[Dict[str, Any]] = []
    for t, mu in s["muerto"].items():
        filas.append(dict(id_muestra=idm, tipo="MUERTO", temp_f=float(t), visc_cp=float(mu)))
    for t, mus in s["vivo"].items():
        for p, mu in zip(_PRES_VIVO, mus):
            if mu is not None:
                filas.append(dict(id_muestra=idm, tipo="VIVO", temp_f=float(t),
                                  presion_psi=float(p), visc_cp=float(mu)))
    for p, vr, y, rho, co in s["ecc"]:
        filas.append(dict(id_muestra=idm, tipo="ECC", temp_f=float(s["cab"]["tyac_f"]),
                          presion_psi=float(p), vol_rel=vr, funcion_y=y, densidad_gcc=rho, co_1_psi=co))
    return pd.DataFrame(filas)


# =====================================================================================
# 5. CLASE BaseDatos
# =====================================================================================
def _sql_tipo(campo: CampoSpec) -> str:
    return "REAL" if campo.tipo == "float" else "TEXT"


def _limpio_sql(v: Any) -> Any:
    """Valor Python/pandas -> valor aceptado por sqlite3 (NaN/NaT -> None, fechas -> ISO)."""
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return None if pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d")
    if isinstance(v, (np.bool_, bool)):
        return int(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if v is pd.NaT:
        return None
    return v


class BaseDatos:
    """Acceso a 'nodal_bcp.db'. Cada operación abre su propia conexión (seguro con hilos de la GUI)."""

    def __init__(self, ruta: str | Path | None = None, bitacora: Optional[Bitacora] = None) -> None:
        self.ruta = Path(ruta) if ruta else RUTA_DB_DEFECTO
        self.bitacora = bitacora or obtener_bitacora()
        self._lock = threading.RLock()
        self.inicializar()

    # ---------------------------------------------------------------- conexión
    @contextmanager
    def _conn(self):
        with self._lock:
            con = sqlite3.connect(str(self.ruta), timeout=30)
            con.execute("PRAGMA foreign_keys=ON")
            try:
                yield con
                con.commit()
            except Exception:
                con.rollback()
                raise
            finally:
                con.close()

    def ejecutar(self, sql: str, params: Sequence[Any] = ()) -> None:
        with self._conn() as con:
            con.execute(sql, tuple(params))

    def consultar(self, sql: str, params: Sequence[Any] = ()) -> pd.DataFrame:
        with self._conn() as con:
            return pd.read_sql_query(sql, con, params=tuple(params))

    # --------------------------------------------------------------- esquema
    def inicializar(self) -> None:
        """Crea tablas (si no existen), agrega columnas nuevas, carga configuración y semillas."""
        with self._conn() as con:
            for nombre, d in ESQUEMA_TABLAS.items():
                self._crear_tabla(con, nombre, d["cols"], d["pk"], d.get("autoinc", False))
            for ent in ENTIDADES.values():
                if ent.tabla in ESQUEMA_TABLAS:
                    continue                      # (pvt_laboratorio ya está en ESQUEMA_TABLAS)
                cols = [(c.clave, _sql_tipo(c)) for c in ent.campos]
                cols += [("origen", "TEXT"), ("actualizado", "TEXT")]
                self._crear_tabla(con, ent.tabla, cols, ent.claves, False)
            # Índices de consulta frecuentes
            con.execute("CREATE INDEX IF NOT EXISTS ix_pruebas_pozo ON pruebas_pozo(id_pozo, fecha)")
            con.execute("CREATE INDEX IF NOT EXISTS ix_puntos_muestra ON pvt_lab_puntos(id_muestra, tipo)")
            con.execute("CREATE INDEX IF NOT EXISTS ix_bitacora_pozo ON bitacora(id_pozo, fecha_hora)")
            for k, (v, _desc) in CONFIG_DEFECTO.items():
                con.execute("INSERT OR IGNORE INTO config(clave, valor) VALUES (?, ?)", (k, str(v)))
            # Migraciones: una base creada con una versión anterior conserva el valor viejo (INSERT OR IGNORE no lo toca).
            # Solo se reemplaza si sigue valiendo EXACTAMENTE el antiguo valor por defecto (si el usuario lo cambió, se respeta).
            for k, viejo, nuevo in CONFIG_MIGRACIONES:
                con.execute("UPDATE config SET valor=? WHERE clave=? AND valor=?", (str(nuevo), k, str(viejo)))
        self._sembrar_pvt_lab()

    @staticmethod
    def _crear_tabla(con: sqlite3.Connection, nombre: str, cols: List[Tuple[str, str]],
                     pk: Tuple[str, ...], autoinc: bool) -> None:
        defs = []
        for n, t in cols:
            if autoinc and n == pk[0]:
                defs.append(f"{n} INTEGER PRIMARY KEY AUTOINCREMENT")
            else:
                defs.append(f"{n} {t}")
        if not autoinc:
            defs.append(f"PRIMARY KEY ({', '.join(pk)})")
        con.execute(f"CREATE TABLE IF NOT EXISTS {nombre} ({', '.join(defs)})")
        existentes = {r[1] for r in con.execute(f"PRAGMA table_info({nombre})")}
        for n, t in cols:                       # migración: columnas añadidas en versiones nuevas
            if n not in existentes:
                con.execute(f"ALTER TABLE {nombre} ADD COLUMN {n} {t}")

    def _sembrar_pvt_lab(self) -> None:
        """Precarga los informes laboratory si la muestra aún no existe (idempotente)."""
        existentes = set(self.consultar("SELECT id_muestra FROM pvt_laboratorio")["id_muestra"])
        for s in PVT_SEMILLA:
            if s["cab"]["id_muestra"] in existentes:
                continue
            self.guardar_pvt_lab(s["cab"], _puntos_desde_semilla(s), silencioso=True)
            self.bitacora.info("base_datos", f"PVT de laboratorio precargado: {s['cab']['id_muestra']} "
                               f"({s['cab']['arena']}) - {s['cab']['informe']}")

    # ----------------------------------------------------- filas y DataFrames
    def reemplazar_filas(self, tabla: str, df: pd.DataFrame) -> int:
        """INSERT OR REPLACE de un DataFrame (solo columnas que existan en la tabla)."""
        if df is None or df.empty:
            return 0
        validas = [n for n, _ in ESQUEMA_TABLAS[tabla]["cols"]] if tabla in ESQUEMA_TABLAS else list(df.columns)
        cols = [c for c in df.columns if c in validas]
        if not cols:
            return 0
        sql = f"INSERT OR REPLACE INTO {tabla} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        filas = [tuple(_limpio_sql(v) for v in r) for r in df[cols].itertuples(index=False, name=None)]
        with self._conn() as con:
            con.executemany(sql, filas)
        return len(filas)

    def borrar_donde(self, tabla: str, where: str, params: Sequence[Any] = ()) -> None:
        self.ejecutar(f"DELETE FROM {tabla} WHERE {where}", params)

    def leer_tabla(self, tabla: str, where: str = "", params: Sequence[Any] = (),
                   orden: str = "") -> pd.DataFrame:
        sql = f"SELECT * FROM {tabla}" + (f" WHERE {where}" if where else "") + \
              (f" ORDER BY {orden}" if orden else "")
        return self.consultar(sql, params)

    # ----------------------------------------------------------- configuración
    def get_config(self, clave: str, defecto: Any = None) -> Any:
        df = self.consultar("SELECT valor FROM config WHERE clave=?", (clave,))
        if df.empty:
            return defecto if defecto is not None else CONFIG_DEFECTO.get(clave, (None,))[0]
        v = df.iloc[0, 0]
        ref = CONFIG_DEFECTO.get(clave, (None,))[0]
        if isinstance(ref, float):
            try:
                return float(v)
            except (TypeError, ValueError):
                return ref
        return v

    def set_config(self, clave: str, valor: Any) -> None:
        self.ejecutar("INSERT OR REPLACE INTO config(clave, valor) VALUES (?, ?)", (clave, str(valor)))
        self.bitacora.info("base_datos", f"Configuración '{clave}' = {valor}")

    def config_completa(self) -> Dict[str, Any]:
        return {k: self.get_config(k) for k in CONFIG_DEFECTO}

    # ------------------------------------------------------------------- pozos
    def asegurar_pozo(self, id_pozo: str, codigo_oficial: Optional[str] = None,
                      arena: Optional[str] = None, macolla: Optional[str] = None) -> None:
        """Crea el pozo si no existe y completa (sin pisar con vacíos) código/arena/macolla."""
        ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as con:
            con.execute("INSERT OR IGNORE INTO pozos(id_pozo, actualizado) VALUES (?, ?)", (id_pozo, ahora))
            for col, val in (("codigo_oficial", codigo_oficial), ("arena", arena), ("macolla", macolla)):
                if val:
                    con.execute(f"UPDATE pozos SET {col}=?, actualizado=? WHERE id_pozo=?", (val, ahora, id_pozo))

    def listar_pozos(self) -> pd.DataFrame:
        return self.leer_tabla("pozos", orden="id_pozo")

    def arena_de(self, id_pozo: str) -> Optional[str]:
        df = self.consultar("SELECT arena FROM pozos WHERE id_pozo=?", (id_pozo,))
        return None if df.empty or pd.isna(df.iloc[0, 0]) else str(df.iloc[0, 0])

    # ------------------------------------------------- campos manuales (formularios)
    def validar(self, entidad: str, datos: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """
        Valida y normaliza un registro manual según `ENTIDADES[entidad]`.
        Devuelve (registro_limpio, lista_de_errores). Acepta '1.500', '2,83', ' xx2-05 ', etc.
        Los campos vacíos quedan en None (los OBLIGATORIOS faltantes NO son error aquí: se
        reportan con `campos_faltantes`, para poder guardar datos parciales).
        """
        spec = ENTIDADES[entidad]
        limpio: Dict[str, Any] = {}
        errores: List[str] = []
        for c in spec.campos:
            bruto = datos.get(c.clave)
            vacio = bruto is None or (isinstance(bruto, float) and np.isnan(bruto)) or \
                (isinstance(bruto, str) and bruto.strip() == "")
            if vacio:
                limpio[c.clave] = None
                if c.es_clave:
                    errores.append(f"'{c.etiqueta}' es obligatorio (identifica el registro).")
                continue
            if c.tipo == "float":
                v = parsear_numero(bruto, miles_punto=c.miles_punto)
                if np.isnan(v):
                    errores.append(f"{c.etiqueta}: '{bruto}' no es un número válido (formato: {c.formato}).")
                    limpio[c.clave] = None
                    continue
                if (c.minimo is not None and v < c.minimo) or (c.maximo is not None and v > c.maximo):
                    errores.append(f"{c.etiqueta}: {v:g} {c.unidad} fuera del rango {c.minimo:g}-{c.maximo:g}.")
                    limpio[c.clave] = None
                    continue
                limpio[c.clave] = v
            elif c.tipo == "opcion":
                txt = str(bruto).strip().upper()
                m = {o.upper(): o for o in c.opciones}
                if txt in m:
                    limpio[c.clave] = m[txt]
                else:
                    errores.append(f"{c.etiqueta}: '{bruto}' no es válido ({c.formato}).")
                    limpio[c.clave] = None
            else:
                txt = re.sub(r"\s+", " ", str(bruto).strip())
                if c.clave == "id_pozo":
                    txt = txt.upper().replace("_", "-").replace(" ", "-")
                    if not re.fullmatch(r"[A-Z]{2}\d-\d{1,3}", txt):
                        errores.append(f"Pozo: '{bruto}' no tiene el formato XX2-05.")
                        limpio[c.clave] = None
                        continue
                    pre, n = txt.split("-")
                    txt = f"{pre}-{int(n):02d}"
                elif c.clave in ("marca", "modelo"):
                    txt = txt.upper()
                limpio[c.clave] = txt
        return limpio, errores

    def _clave_dict(self, entidad: str, datos: Dict[str, Any]) -> Dict[str, Any]:
        return {k: datos.get(k) for k in ENTIDADES[entidad].claves}

    def guardar_manual(self, entidad: str, datos: Dict[str, Any], origen: str = "MANUAL",
                       sobrescribir_con_vacio: bool = False) -> Tuple[bool, List[str]]:
        """
        Valida y guarda (upsert) un registro manual. Si ya existe, los campos vacíos NO borran
        valores previos (salvo `sobrescribir_con_vacio=True`).
        """
        limpio, errores = self.validar(entidad, datos)
        spec = ENTIDADES[entidad]
        if any(limpio.get(k) is None for k in spec.claves):
            return False, errores or ["Falta la clave del registro."]
        # Un campo con error no se guarda, pero el resto sí (se informan los errores)
        previo = self.leer_manual(entidad, self._clave_dict(entidad, limpio), aplicar_defectos=False)
        fusion = dict(previo or {})
        for k, v in limpio.items():
            if v is not None or sobrescribir_con_vacio or k in spec.claves:
                fusion[k] = v
        if entidad == "catalogo_bomba" and fusion.get("desplazamiento_cc_rev") is None \
                and fusion.get("desplazamiento_bpd_rpm"):
            fusion["desplazamiento_cc_rev"] = round(fusion["desplazamiento_bpd_rpm"] * 158987.3 / 1440.0, 1)
        fusion["origen"] = origen
        fusion["actualizado"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cols = [c.clave for c in spec.campos] + ["origen", "actualizado"]
        sql = (f"INSERT OR REPLACE INTO {spec.tabla} ({', '.join(cols)}) "
               f"VALUES ({', '.join('?' * len(cols))})")
        with self._conn() as con:
            con.execute(sql, tuple(_limpio_sql(fusion.get(c)) for c in cols))
        if entidad in ("geometria_pozo", "fluidos_pozo"):
            self.asegurar_pozo(limpio["id_pozo"])
        self.bitacora.info("base_datos", f"Datos manuales guardados ({spec.titulo}): "
                           f"{', '.join(str(limpio[k]) for k in spec.claves)} [{origen}]",
                           id_pozo=limpio.get("id_pozo"))
        return (len(errores) == 0), errores

    def leer_manual(self, entidad: str, clave: Dict[str, Any],
                    aplicar_defectos: bool = True) -> Optional[Dict[str, Any]]:
        """Devuelve el registro (dict) o None. Con `aplicar_defectos` rellena vacíos con los valores por defecto."""
        spec = ENTIDADES[entidad]
        where = " AND ".join(f"{k}=?" for k in spec.claves)
        df = self.consultar(f"SELECT * FROM {spec.tabla} WHERE {where}", [clave.get(k) for k in spec.claves])
        if df.empty:
            return None
        reg = {k: (None if pd.isna(v) else v) for k, v in df.iloc[0].to_dict().items()}
        if aplicar_defectos:
            reg = self._con_defectos(entidad, reg)
        return reg

    def _con_defectos(self, entidad: str, reg: Dict[str, Any]) -> Dict[str, Any]:
        reg = dict(reg)
        usados: List[str] = []
        for c in ENTIDADES[entidad].campos:
            if reg.get(c.clave) is None:
                dflt = c.defecto
                if entidad == "fluidos_pozo" and c.clave == "sgg":
                    dflt = self.get_config("sgg_defecto")
                elif entidad == "fluidos_pozo" and c.clave == "sgw":
                    dflt = self.get_config("sgw_defecto")
                elif entidad == "catalogo_bomba" and c.clave == "eficiencia_nueva_frac":
                    dflt = self.get_config("fc_bomba_nueva")
                if dflt is not None:
                    reg[c.clave] = dflt
                    usados.append(c.clave)
        reg["_defectos_usados"] = usados
        return reg

    def listar_manual(self, entidad: str) -> pd.DataFrame:
        spec = ENTIDADES[entidad]
        return self.leer_tabla(spec.tabla, orden=", ".join(spec.claves))

    def prellenar_si_vacio(self, entidad: str, clave: Dict[str, Any], valores: Dict[str, Any],
                           origen: str = "PRELLENADO") -> List[str]:
        """
        Completa SOLO los campos que estén vacíos (nunca pisa lo que escribió el usuario).
        Devuelve la lista de campos efectivamente rellenados.
        """
        spec = ENTIDADES[entidad]
        previo = self.leer_manual(entidad, clave, aplicar_defectos=False) or {}
        nuevos = {k: v for k, v in valores.items()
                  if v is not None and not (isinstance(v, float) and np.isnan(v)) and previo.get(k) is None}
        if not nuevos:
            return []
        datos = {**clave, **nuevos}
        limpio, errores = self.validar(entidad, datos)
        nuevos_ok = {k: limpio[k] for k in nuevos if limpio.get(k) is not None}
        if not nuevos_ok:
            return []
        self.guardar_manual(entidad, {**clave, **nuevos_ok}, origen=origen)
        return list(nuevos_ok)

    def campos_faltantes(self, id_pozo: str) -> Dict[str, List[Dict[str, str]]]:
        """
        Lista, por módulo de cálculo (PVT/IPR/VLP/BOMBA), los campos OBLIGATORIOS o RECOMENDADOS
        que faltan para el pozo. Cada ítem: {'campo','etiqueta','unidad','nivel','formato','entidad'}.
        La GUI lo usa para pintar de rojo/ámbar los formularios y bloquear cálculos incompletos.
        """
        faltan: Dict[str, List[Dict[str, str]]] = {m: [] for m in MODULOS}

        def revisar(entidad: str, reg: Optional[Dict[str, Any]], solo_modulos: Optional[Sequence[str]] = None):
            for c in ENTIDADES[entidad].campos:
                if c.requerido == "OPCIONAL" or c.clave in ("marca", "modelo", "id_pozo", "id_muestra"):
                    continue        # opcionales y claves (ya conocidas) no se reportan como faltantes
                mod = c.modulo or "PVT"
                if solo_modulos and mod not in solo_modulos:
                    continue
                if reg is None or reg.get(c.clave) is None:
                    faltan[mod].append(dict(campo=c.clave, etiqueta=c.etiqueta, unidad=c.unidad,
                                            nivel=c.requerido, formato=c.formato, entidad=entidad))

        revisar("geometria_pozo", self.leer_manual("geometria_pozo", {"id_pozo": id_pozo}))
        fl = self.leer_manual("fluidos_pozo", {"id_pozo": id_pozo})
        revisar("fluidos_pozo", fl)
        # api_crudo puede heredarse de un PVT de arena: si hay lab para la arena no se exige
        arena = self.arena_de(id_pozo)
        if arena and (fl is None or fl.get("api_crudo") is None) and self.hay_pvt_lab(id_pozo, arena):
            faltan["PVT"] = [f for f in faltan["PVT"] if f["campo"] != "api_crudo"]
        # Bomba vigente -> ficha de catálogo
        b = self.bomba_actual(id_pozo)
        if b is None:
            faltan["BOMBA"].append(dict(campo="bomba_actual", etiqueta="Bomba instalada (REPORTE)", unidad="",
                                        nivel="OBLIGATORIO", formato="cargar el REPORTE", entidad="bombas_instaladas"))
        else:
            cat = self.leer_manual("catalogo_bomba", {"marca": b.get("marca"), "modelo": b.get("modelo")})
            revisar("catalogo_bomba", cat, solo_modulos=("BOMBA",))
        return faltan

    # -------------------------------------------------------------------- bombas
    def bomba_actual(self, id_pozo: str) -> Optional[Dict[str, Any]]:
        df = self.consultar("SELECT * FROM bombas_instaladas WHERE id_pozo=? AND estado='ACTUAL' "
                            "ORDER BY fecha_activacion DESC LIMIT 1", (id_pozo,))
        return None if df.empty else {k: (None if pd.isna(v) else v) for k, v in df.iloc[0].to_dict().items()}

    # --------------------------------------------------------------- PVT de lab
    def guardar_pvt_lab(self, cabecera: Dict[str, Any], puntos: Optional[pd.DataFrame] = None,
                        silencioso: bool = False) -> None:
        """Guarda/actualiza una muestra PVT (cabecera + puntos de viscosidad/ECC)."""
        df = pd.DataFrame([{k: cabecera.get(k) for k in [n for n, _ in ESQUEMA_TABLAS["pvt_laboratorio"]["cols"]]}])
        self.reemplazar_filas("pvt_laboratorio", df)
        idm = cabecera["id_muestra"]
        if puntos is not None:
            self.borrar_donde("pvt_lab_puntos", "id_muestra=?", (idm,))
            p = puntos.copy()
            p["id_muestra"] = idm
            p = p.drop(columns=[c for c in ("id",) if c in p.columns])
            self.reemplazar_filas("pvt_lab_puntos", p)
        if not silencioso:
            self.bitacora.info("base_datos", f"Muestra PVT guardada: {idm} ({cabecera.get('arena')})")

    def listar_pvt_lab(self) -> pd.DataFrame:
        return self.leer_tabla("pvt_laboratorio", orden="id_muestra")

    def leer_pvt_lab(self, id_muestra: str) -> Tuple[Optional[Dict[str, Any]], pd.DataFrame]:
        cab = self.leer_tabla("pvt_laboratorio", "id_muestra=?", (id_muestra,))
        pts = self.leer_tabla("pvt_lab_puntos", "id_muestra=?", (id_muestra,), orden="tipo, temp_f, presion_psi")
        if cab.empty:
            return None, pts
        return {k: (None if pd.isna(v) else v) for k, v in cab.iloc[0].to_dict().items()}, pts

    def hay_pvt_lab(self, id_pozo: str, arena: Optional[str]) -> bool:
        df = self.listar_pvt_lab()
        if df.empty:
            return False
        if (df["pozo_origen"] == id_pozo).any():
            return True
        return bool(arena) and (df["arena"].astype(str).str.upper() == str(arena).upper()).any()

    # ----------------------------------------------------------------- bitácora
    def insertar_bitacora(self, e: Dict[str, Any]) -> None:
        self.ejecutar("INSERT INTO bitacora(fecha_hora, modulo, nivel, id_pozo, mensaje, detalle) "
                      "VALUES (?,?,?,?,?,?)",
                      (e["fecha_hora"], e["modulo"], e["nivel"], e.get("id_pozo"), e["mensaje"], e.get("detalle")))

    def leer_bitacora(self, id_pozo: Optional[str] = None, limite: int = 1000) -> pd.DataFrame:
        if id_pozo:
            return self.consultar("SELECT * FROM bitacora WHERE id_pozo=? ORDER BY id DESC LIMIT ?", (id_pozo, limite))
        return self.consultar("SELECT * FROM bitacora ORDER BY id DESC LIMIT ?", (limite,))

    # ------------------------------------------------------------------ utilidades
    def resumen(self) -> Dict[str, int]:
        """Número de filas por tabla (para el visor de la pestaña 'Ingesta y Base de Datos')."""
        out = {}
        with self._conn() as con:
            tablas = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                                "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            for t in tablas:
                out[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return out

    def vaciar_datos_importados(self) -> None:
        """Borra solo los datos que vienen de los Excel (conserva campos manuales, catálogo, PVT y config)."""
        for t in ("reporte_estado", "cierre_mensual", "bombas_instaladas", "pruebas_pozo", "sensor_fondo"):
            self.ejecutar(f"DELETE FROM {t}")
        self.bitacora.aviso("base_datos", "Datos importados de Excel eliminados (se conservan manuales/PVT/config).")


def especificacion_como_tabla(entidad: str) -> pd.DataFrame:
    """Tabla legible con formato/unidad/rango de cada campo manual (para documentación y GUI)."""
    spec = ENTIDADES[entidad]
    return pd.DataFrame([dict(campo=c.clave, etiqueta=c.etiqueta, unidad=c.unidad, requerido=c.requerido,
                              formato=c.formato, ejemplo=c.ejemplo, ayuda=c.ayuda, modulo=c.modulo)
                         for c in spec.campos])


if __name__ == "__main__":      # python base_datos.py  -> crea la BD y muestra el formato de los campos manuales
    import sys
    bd = BaseDatos()
    print(f"Base de datos: {bd.ruta}")
    print(pd.Series(bd.resumen()).to_string())
    if "--campos" in sys.argv:
        pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 200)
        for e in ENTIDADES:
            print("\n=== " + ENTIDADES[e].titulo)
            print(especificacion_como_tabla(e)[["campo", "unidad", "requerido", "formato", "ejemplo"]].to_string(index=False))
