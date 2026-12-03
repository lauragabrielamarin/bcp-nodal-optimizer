# -*- coding: utf-8 -*-
"""
ingesta_datos.py
================
Módulo 1 - Ingesta, limpieza y CRUCE TEMPORAL de los native operator Excel reports.

Lee SIN EDITAR los archivos originales (uno solo con pestañas, o varios archivos
independientes) y los deja normalizados en 'nodal_bcp.db':

    Pestaña / archivo           Qué aporta                                  Tabla SQLite
    --------------------------  ------------------------------------------  -----------------
    REPORTE (nov-2026)          estado ACTUAL: bomba instalada, RPM, torque,   reporte_estado
                                nivel, PBA actual, fecha de activación
    Cierre oct. 2026            arena, P*, IP, %AyS, RGP, acumulados           cierre_mensual
    Prueba contra tanque        pruebas reales (tanque)                        pruebas_pozo
    Pruebas VOX ANALYZER        pruebas reales (multifásico)                   pruebas_pozo
    Historial data sensor       PIP/PD/T de fondo (wells with downhole gauge)             sensor_fondo
    (Geometría / PVT)           ver plantilla manual (no vienen en el modelo)  tablas manuales

Qué resuelve este módulo (trampas reales detectadas en el Excel modelo):
  * Detecta dinámicamente la fila de encabezado (fila que contiene 'POZO'); ignora filas
    decorativas, super-encabezados combinados y filas de totales ('TOTAL DEMO: 6').
  * Encabezados repetidos ('PIP (PSI)' en sensor y en nivel; 'Qo (BPD)' disponible vs potencial):
    se desambiguan con la fila de GRUPO (celdas combinadas) situada encima.
  * REPORTE y Cierre tienen invertidas las columnas 'POZO' y 'NOMBRE OFICIAL/LOC.':
    el pozo se reconoce por su PATRÓN (DEMO-02 vs OFC-0001), no por el título de la columna.
  * Formato venezolano: '1.371' -> 1371.0 (columnas de miles) ; '2,83' -> 2.83 ; '-' y
    'SIN PIP VALIDA' -> NaN. Fracciones vs porcentajes (0.59 vs 59) unificadas a fracción.
  * Fecha del REPORTE: se deduce como FECHA ACTIVACION + RUN DAY (coincide en los 6 pozos).
  * CRUCE TEMPORAL: a cada prueba histórica se le asigna la bomba (CAP BCP) que estaba
    instalada en la fecha de la prueba. La bomba anterior se reconstruye comparando el
    desplazamiento del Cierre (26-oct) con el del REPORTE (bomba nueva).

Uso por línea de comandos (prueba rápida):
    python ingesta_datos.py archivo.xlsx [otro.xlsx ...] [--db nodal_bcp.db]
    python ingesta_datos.py --plantilla Plantilla_Datos_Manuales.xlsx

Dependencias: pandas, numpy, openpyxl.
"""
from __future__ import annotations

import datetime as _dt
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from auditoria_log import Bitacora, obtener_bitacora
from base_datos import (ENTIDADES, BaseDatos, fecha_iso, parsear_fecha, parsear_numero)

MOD = "ingesta_datos"


class ErrorIngesta(Exception):
    """Error recuperable de lectura (el archivo se omite y se registra en la bitácora)."""


# =====================================================================================
# 1. NORMALIZACIÓN DE TEXTO E IDENTIFICADORES
# =====================================================================================
def normalizar_texto(s: Any) -> str:
    """MAYÚSCULAS, sin acentos, saltos de línea y espacios múltiples colapsados."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = unicodedata.normalize("NFKD", str(s))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.replace("\n", " ").replace("\r", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", t).strip().upper()


_RE_ID_POZO = re.compile(r"^([A-Z]{2,6}\d?)[-_ ]\s*0*(\d{1,3})$")
_RE_COD_OFICIAL = re.compile(r"^([A-Z]{2,6}\d?)-?(\d{4})$")


def normalizar_id_pozo(x: Any) -> Optional[str]:
    """'demo 5', 'DEMO_05', 'DEMO-5' -> 'DEMO-05'. Devuelve None si no tiene forma de pozo."""
    t = normalizar_texto(x)
    m = _RE_ID_POZO.match(t)
    return f"{m.group(1)}-{int(m.group(2)):02d}" if m else None


def normalizar_codigo_oficial(x: Any) -> Optional[str]:
    """'OFC0001' / 'OFC-0001' -> 'OFC-0001'."""
    m = _RE_COD_OFICIAL.match(normalizar_texto(x))
    return f"{m.group(1)}-{m.group(2)}" if m else None


def a_fraccion(v: float) -> float:
    """Eficiencias: 0.59 -> 0.59 ; 59 -> 0.59 (si el valor > 1.5 se asume porcentaje)."""
    if v is None or np.isnan(v):
        return np.nan
    return v / 100.0 if v > 1.5 else v


def _a_horas(v: Any) -> float:
    """'12:00' (datetime.time) -> 12.0 h ; número -> número."""
    if isinstance(v, _dt.time):
        return v.hour + v.minute / 60.0 + v.second / 3600.0
    if isinstance(v, _dt.timedelta):
        return v.total_seconds() / 3600.0
    if isinstance(v, _dt.datetime):
        return v.hour + v.minute / 60.0
    return parsear_numero(v)


# =====================================================================================
# 2. MAPAS DE COLUMNAS  (nombre canónico, regex del encabezado, regex del grupo | None)
#    Los encabezados se comparan ya normalizados (mayúsculas, sin acentos).
# =====================================================================================
MAPA_REPORTE = [
    ("nombre_oficial", r"^NOMBRE OFICIAL", None), ("pozo", r"^POZO$", None),
    ("p_yac_psi", r"^P YAC", None), ("pwf_optima_psi", r"^PWF", None), ("pot_bnpd", r"^POT\b", None),
    ("marca", r"^MARCA", None), ("modelo", r"^MODELO", None),
    ("cap_bcp_bpd_rpm", r"^CAP BCP", None), ("efic_frac", r"^%?\s*EFIC", None),
    ("fecha_activacion", r"FECHA ACTIVACION", None), ("run_day", r"^RUN DAY", None),
    ("separador_gas", r"SEPARADOR DE GAS", None), ("tipo_completacion", r"TIPO COMPLETACION", None),
    ("condicion", r"^CONDICION", None), ("categoria", r"^CATEGORIA", None),
    ("rpm_operacion", r"^RPM DE OPERACION", None), ("rpm_actual", r"^RPM ACTUAL", None),
    ("torque_lbft", r"^TORQUE", None), ("amp", r"^AMP", None), ("estatus", r"^ESTATUS", None),
    ("fecha_ult_pip", r"FECHA ULT\.? PIP", None),
    ("pip_nivel_psi", r"^PIP", r"REGISTRO DE NIVEL"), ("pip_sensor_psi", r"^PIP", r"SENSOR"),
    ("p_descarga_psi", r"^PRESION DESCARGA", None), ("temp_sensor_f", r"^TEMP", None),
    ("pip_vs_popt", r"ULTIMA PIP", None), ("p_cabezal_psi", r"^P CBZL", None),
    ("t_linea_f", r"^T\.? EN LINEA", None), ("prod_disponible_bnpd", r"^PROD DISPONIBLE", None),
    ("pba_actual_bnpd", r"^PBA ACTUAL", None), ("diferida_bnpd", r"^DIFERIDA", None),
    ("prof_bb_tvd_ft", r"^PROF BB", None), ("fecha_ult_rg", r"FECHA ULT\.? RG", None),
    ("nf_pies", r"^NF\b", None), ("pct_liq", r"^% ?LIQ", None), ("sum_pies_tvd", r"^SUM\b", None),
    ("rpm_nivel", r"^RPM$", r"REGISTRO DE NIVEL"), ("bsw_pct", r"^% ?BSW", None),
    ("comentarios", r"^COMENTARIOS", None),
]
MAPA_CIERRE = [
    ("loc", r"^LOC", None), ("pozo", r"^POZO$", None), ("arena", r"^ARENA", None),
    ("delta_pd_py", r"^Δ\s*\(PD", None),
    ("qo_disp_bpd", r"^QO \(BPD\)", r"PRODUCCION DISP"), ("qw_disp_bapd", r"^QW", r"PRODUCCION DISP"),
    ("qg_disp_mpcn", r"^QG", r"PRODUCCION DISP"),
    ("qo_pot_bpd", r"^QO \(BPD\)", r"POTENCIAL"), ("qw_pot_bapd", r"^QW", r"POTENCIAL"),
    ("qg_pot_mpcn", r"^QG", r"POTENCIAL"),
    ("q_bruto", r"^Q BRUTO", None), ("qo_max_bpd", r"^QO MAX", None), ("ip_bpd_psi", r"^IP\b", None),
    ("ays_pct", r"^% ?AYS", None), ("rgp_pcn_bn", r"^RGP", None), ("delta_p_psi", r"^ΔP", None),
    ("p_opt_psi", r"^P OPT", None), ("pip_psi", r"^PIP", None), ("p_estatica_psi", r"^P\*", None),
    ("acum_np_bls", r"^ACUM XP", None), ("acum_wp_bls", r"^ACUM AGUA", None),
    ("acum_gp_mscf", r"^ACUM GAS", None), ("categoria", r"^CATEGORIA", None), ("rpm", r"^RPM", None),
    ("desp_bpd_rpm", r"^DESP", None), ("efic_bcp_frac", r"^EFF", None),
    ("tipo_prueba", r"^TIPO DE PRUEBA", None), ("fecha_prueba", r"^FECHA PRUEBA", None),
    ("sensor", r"^SENSOR", None), ("nivel", r"^NIVEL", None), ("comentario", r"^COMENTARIO", None),
]
MAPA_TANQUE = [
    ("fecha", r"^FECHA$", None), ("pozo", r"^POZO$", None), ("potencial_bpd", r"^POTENCIAL", None),
    ("rpm", r"^RPM$", None), ("torque_lbft", r"^TORQUE", None), ("amp", r"^AMP", None),
    ("nro_prueba", r"^NRO", None), ("duracion_h", r"^DURACION", None), ("qt_bpd", r"^BTPD", None),
    ("qb_bpd", r"^BBPD", None), ("bsw_pct", r"BSW", None), ("qdil_bdnpd", r"^I\.?D\.?\b", None),
    ("qo_bnpd", r"^BNPD", None), ("pip_psi", r"^PIP$", None), ("fecha_pip", r"^FECHA PIP", None),
    ("rpm_pip", r"^RPM#2", None), ("validacion", r"^VALIDACION", None),
    ("efic_bcp_frac", r"^EFICIENCIA", None), ("comentarios", r"^COMENTARIOS", None),
]
MAPA_VOX = [
    ("pozo", r"^POZO$", None), ("nro_prueba", r"^N[°O]$", None), ("fecha", r"^FECHA", None),
    ("duracion_h", r"^DURACION", None), ("rpm", r"^RPM", None), ("pip_psi", r"^PIP", None),
    ("qt_bpd", r"^BTPD", None), ("qb_bpd", r"^BBPD", None), ("qo_bnpd", r"^BNPD", None),
    ("qdil_bdnpd", r"^BDNPD", None), ("qw_bapd", r"^BAPD", None), ("qg_mpcn", r"^MPCSTD", None),
    ("rgp_pcn_bn", r"^RGP", None), ("p_cabezal_psi", r"^P CBZAL", None), ("p_casing_psi", r"^P CSG", None),
    ("temp_f", r"^T[°]?\s?F$", None), ("bsw_pct", r"BSW", None), ("api_mezcla", r"^[°º]?\s?API", None),
    ("efic_bcp_frac", r"^EFICIENCIA", None), ("validacion", r"^VALIDACION", None),
    ("comentarios", r"^OBSERVACIONES", None),
]
MAPA_SENSOR = [
    ("fecha", r"^FECHA", None), ("pozo", r"^POZO$", None), ("pip_psi", r"^PIP", None),
    ("pd_psi", r"^PD", None), ("temp_f", r"^T\s*\(", None), ("rpm", r"^RPM", None), ("amp", r"^AMP", None),
]
MAPAS = {"reporte": MAPA_REPORTE, "cierre": MAPA_CIERRE, "tanque": MAPA_TANQUE,
         "vox": MAPA_VOX, "sensor": MAPA_SENSOR}

# Tipos de dato por columna canónica
COLS_TEXTO = {"nombre_oficial", "pozo", "loc", "marca", "modelo", "separador_gas", "tipo_completacion",
              "condicion", "estatus", "pip_vs_popt", "comentarios", "comentario", "validacion", "arena",
              "tipo_prueba", "sensor", "nivel"}
COLS_FECHA = {"fecha_activacion", "fecha_ult_pip", "fecha_ult_rg", "fecha", "fecha_pip", "fecha_prueba"}
COLS_MILES = {"prof_bb_tvd_ft", "nf_pies", "sum_pies_tvd", "acum_np_bls", "acum_wp_bls", "acum_gp_mscf",
              "pot_bnpd", "p_yac_psi", "p_estatica_psi", "qg_mpcn", "qg_disp_mpcn", "qg_pot_mpcn"}
COLS_FRACCION = {"efic_frac", "efic_bcp_frac"}


# =====================================================================================
# 3. LECTURA CRUDA, ENCABEZADOS, CLASIFICACIÓN DE HOJAS
# =====================================================================================
def leer_archivo_crudo(ruta: str | Path) -> Dict[str, pd.DataFrame]:
    """Lee TODAS las pestañas de un .xlsx/.xlsm (o un .csv) sin interpretar encabezados."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise ErrorIngesta(f"No existe el archivo: {ruta}")
    try:
        if ruta.suffix.lower() == ".csv":
            return {ruta.stem: pd.read_csv(ruta, header=None, dtype=object, sep=None, engine="python")}
        return pd.read_excel(ruta, sheet_name=None, header=None, dtype=object)
    except Exception as e:                                          # archivo abierto, corrupto, etc.
        raise ErrorIngesta(f"No se pudo leer '{ruta.name}': {e}") from e


def detectar_fila_encabezado(raw: pd.DataFrame, claves: Sequence[str] = ("POZO",),
                             max_filas: int = 40) -> Optional[int]:
    """Índice (0-based) de la primera fila que contiene una celda exactamente igual a alguna clave."""
    for i in range(min(max_filas, len(raw))):
        celdas = {normalizar_texto(v) for v in raw.iloc[i].tolist()}
        if any(k in celdas for k in claves):
            return i
    return None


def _es_texto_util(v: Any) -> bool:
    """True si la celda es un texto no vacío que no es un simple número (sirve para detectar la fila de grupos)."""
    if not isinstance(v, str) or v.strip() == "":
        return False
    return not re.fullmatch(r"[\d.,\s]+", v.strip())


def construir_encabezados(raw: pd.DataFrame, fila_enc: int) -> List[Tuple[str, str]]:
    """
    Devuelve [(grupo, encabezado)] por columna. El GRUPO sale de la fila inmediatamente superior
    cuando ésta tiene >= 2 textos (super-encabezados combinados), propagado hacia la derecha.
    Encabezados duplicados dentro del mismo grupo se renombran 'X', 'X#2', 'X#3'.
    """
    enc = [normalizar_texto(v) for v in raw.iloc[fila_enc].tolist()]
    grupos = [""] * len(enc)
    if fila_enc > 0:
        fila_g = raw.iloc[fila_enc - 1].tolist()
        if sum(_es_texto_util(v) for v in fila_g) >= 2:
            actual = ""
            for j, v in enumerate(fila_g):
                if _es_texto_util(v):
                    actual = normalizar_texto(v)
                grupos[j] = actual
    vistos: Dict[Tuple[str, str], int] = {}
    out: List[Tuple[str, str]] = []
    for g, e in zip(grupos, enc):
        k = (g, e)
        vistos[k] = vistos.get(k, 0) + 1
        out.append((g, e if vistos[k] == 1 or not e else f"{e}#{vistos[k]}"))
    return out


def mapear_columnas(encabezados: List[Tuple[str, str]],
                    mapa: Sequence[Tuple[str, str, Optional[str]]]) -> Dict[str, int]:
    """canónico -> índice de columna. Cada columna y cada nombre canónico se usa una sola vez."""
    asignado: Dict[str, int] = {}
    usadas: set = set()
    for canon, re_enc, re_grp in mapa:
        for j, (g, e) in enumerate(encabezados):
            if j in usadas or not e:
                continue
            if re.search(re_enc, e) and (re_grp is None or re.search(re_grp, g)):
                asignado[canon] = j
                usadas.add(j)
                break
    return asignado


def clasificar_hoja(nombre: str, raw: pd.DataFrame) -> Optional[str]:
    """Tipo de hoja por su nombre y, si no basta, por su contenido."""
    n = normalizar_texto(nombre)
    reglas = [("PUNTOS", "manual:pvt_puntos"), ("PVT_LAB_CAB", "manual:pvt_lab"), ("PVT LAB CAB", "manual:pvt_lab"),
              ("CATALOGO", "manual:catalogo_bomba"), ("GEOMETR", "manual:pozos"), ("YACIMIENTO", "manual:pozos"),
              ("FLUIDO", "manual:pozos"), ("REPORTE", "reporte"), ("SENSOR", "sensor"), ("TANQUE", "tanque"),
              ("VOX", "vox"), ("MULTIFASICO", "vox"), ("CIERRE", "cierre")]
    for clave, tipo in reglas:
        if clave in n:
            return tipo
    # Por contenido (archivos independientes con nombre libre)
    fila = detectar_fila_encabezado(raw, ("POZO", "ID_POZO", "ID POZO", "LOC."))
    if fila is None:
        return None
    celdas = " | ".join(normalizar_texto(v) for v in raw.iloc[fila].tolist())
    if "FECHA ACTIVACION" in celdas:
        return "reporte"
    if "PD (PSI)" in celdas:
        return "sensor"
    if "FACTOR DE TK" in celdas:
        return "tanque"
    if "BDNPD" in celdas:
        return "vox"
    if "ARENA" in celdas and "IP (BPD/LPC)" in celdas:
        return "cierre"
    return None


# =====================================================================================
# 4. PARSEO DE UNA HOJA NATIVA -> DataFrame con columnas canónicas
# =====================================================================================
def _convertir_columna(canon: str, serie: pd.Series) -> pd.Series:
    if canon in COLS_TEXTO:
        def txt(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return None
            s = re.sub(r"\s+", " ", str(v).replace("\n", " ")).strip()
            return None if s == "" or s == "-" else s
        return serie.map(txt)
    if canon in COLS_FECHA:
        return serie.map(parsear_fecha)
    if canon == "duracion_h":
        return serie.map(_a_horas).astype(float)
    s = serie.map(lambda v: parsear_numero(v, miles_punto=canon in COLS_MILES)).astype(float)
    if canon in COLS_FRACCION:
        s = s.map(a_fraccion)
    return s


def _fecha_de_cabecera(raw: pd.DataFrame, fila_enc: int) -> Optional[pd.Timestamp]:
    """Busca una celda 'FECHA' por encima de la tabla y toma la fecha contigua (debajo o a la derecha)."""
    for i in range(min(fila_enc, len(raw))):
        for j, v in enumerate(raw.iloc[i].tolist()):
            if normalizar_texto(v) == "FECHA":
                cand = []
                if i + 1 < len(raw):
                    cand.append(raw.iat[i + 1, j])
                if j + 1 < raw.shape[1]:
                    cand.append(raw.iat[i, j + 1])
                for c in cand:
                    t = parsear_fecha(c)
                    if not pd.isna(t):
                        return t
    return None


def parsear_hoja_nativa(tipo: str, raw: pd.DataFrame, nombre_hoja: str,
                        bit: Bitacora) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convierte una hoja nativa (reporte/cierre/tanque/vox/sensor) a un DataFrame con columnas
    canónicas y columnas `id_pozo`, `codigo_oficial` ya resueltas. Devuelve (df, meta).
    """
    claves = ("POZO", "LOC.")
    fila_enc = detectar_fila_encabezado(raw, claves)
    if fila_enc is None:
        raise ErrorIngesta(f"Hoja '{nombre_hoja}': no se encontró una fila de encabezado con 'POZO'.")
    encs = construir_encabezados(raw, fila_enc)
    cols = mapear_columnas(encs, MAPAS[tipo])
    if "pozo" not in cols and "loc" not in cols:
        raise ErrorIngesta(f"Hoja '{nombre_hoja}': no hay columna de pozo reconocible.")
    sin_mapear = [e for (g, e), j in zip(encs, range(len(encs))) if e and j not in cols.values()]
    datos = raw.iloc[fila_enc + 1:].reset_index(drop=True)
    df = pd.DataFrame({canon: _convertir_columna(canon, datos.iloc[:, j]) for canon, j in cols.items()})

    # --- Identificación del pozo POR PATRÓN (REPORTE y Cierre traen las columnas invertidas)
    ids, cods = [], []
    cand_cols = [c for c in ("pozo", "nombre_oficial", "loc") if c in df.columns]
    for _, fila in df[cand_cols].iterrows():
        idp, cod = None, None
        for c in cand_cols:
            v = fila[c]
            idp = idp or normalizar_id_pozo(v)
            cod = cod or normalizar_codigo_oficial(v)
        ids.append(idp)
        cods.append(cod)
    df.insert(0, "id_pozo", ids)
    df.insert(1, "codigo_oficial", cods)
    descartadas = int(df["id_pozo"].isna().sum())
    df = df[df["id_pozo"].notna()].reset_index(drop=True)
    df = df.drop(columns=[c for c in ("pozo", "loc", "nombre_oficial") if c in df.columns])

    if "rpm_pip" in df.columns:
        df = df.drop(columns=["rpm_pip"])
    meta = {"hoja": nombre_hoja, "fila_encabezado": fila_enc + 1, "columnas_mapeadas": len(cols),
            "sin_mapear": sin_mapear, "filas": len(df), "descartadas": descartadas,
            "fecha_cabecera": _fecha_de_cabecera(raw, fila_enc)}
    bit.info(MOD, f"Hoja '{nombre_hoja}' ({tipo}): encabezado en fila {fila_enc + 1}; {len(df)} filas de pozo; "
             f"{descartadas} filas descartadas (totales/decorativas); {len(cols)} columnas reconocidas"
             + (f"; sin mapear: {', '.join(sin_mapear[:8])}{'…' if len(sin_mapear) > 8 else ''}" if sin_mapear else ""))
    return df, meta


# =====================================================================================
# 5. CONSTRUCCIÓN DE TABLAS DERIVADAS + CRUCE TEMPORAL
# =====================================================================================
def inferir_fecha_reporte(rep: pd.DataFrame, bit: Bitacora,
                          forzada: Optional[Any] = None) -> pd.Timestamp:
    """Fecha del REPORTE = moda de (FECHA ACTIVACION + RUN DAY). Si no se puede, 'forzada' u hoy."""
    if forzada is not None:
        t = parsear_fecha(forzada)
        if not pd.isna(t):
            bit.decision(MOD, f"Fecha del REPORTE fijada por el usuario: {t:%d/%m/%Y}")
            return t
    if {"fecha_activacion", "run_day"} <= set(rep.columns):
        d = (rep["fecha_activacion"] + pd.to_timedelta(rep["run_day"], unit="D")).dropna()
        if len(d):
            moda = d.mode().iloc[0]
            coincide = int((d == moda).sum())
            bit.decision(MOD, f"Fecha del REPORTE deducida = FECHA ACTIVACION + RUN DAY = {moda:%d/%m/%Y} "
                         f"(coincide en {coincide} de {len(d)} pozos).")
            return moda
    hoy = pd.Timestamp.today().normalize()
    bit.aviso(MOD, f"No se pudo deducir la fecha del REPORTE; se usa la fecha de hoy ({hoy:%d/%m/%Y}). "
              "Puede indicarla manualmente.")
    return hoy


def construir_bombas(rep: pd.DataFrame, cie: pd.DataFrame, bit: Bitacora) -> pd.DataFrame:
    """
    Tabla `bombas_instaladas`: bomba ACTUAL (REPORTE) y, si procede, la ANTERIOR inferida.

    Regla de reconstrucción: el Cierre (fecha de corte Fc) refleja la bomba que estaba instalada
    en Fc. Si la bomba actual se activó DESPUÉS de Fc y su CAP BCP difiere (>2 %) del
    'Desp (bpd/rpm)' del Cierre, entonces el Cierre describe la bomba anterior.
    """
    filas: List[Dict[str, Any]] = []
    if rep is None or rep.empty:
        return pd.DataFrame()
    ult_rep = rep.sort_values("fecha_reporte").groupby("id_pozo").tail(1)
    ult_cie = cie.sort_values("fecha_corte").groupby("id_pozo").tail(1).set_index("id_pozo") \
        if cie is not None and not cie.empty else pd.DataFrame()
    for _, r in ult_rep.iterrows():
        pz, act, cap = r["id_pozo"], r.get("fecha_activacion"), r.get("cap_bcp_bpd_rpm")
        filas.append(dict(id_bomba=f"{pz}|{fecha_iso(act) or 'SIN_FECHA'}|{r.get('modelo')}", id_pozo=pz,
                          marca=r.get("marca"), modelo=r.get("modelo"), cap_bcp_bpd_rpm=cap,
                          fecha_activacion=act, fecha_retiro=pd.NaT, estado="ACTUAL", fuente="REPORTE"))
        if pd.isna(act):
            bit.aviso(MOD, "Bomba actual sin FECHA ACTIVACION: las pruebas históricas se asignarán a esta bomba.", pz)
        if pz in getattr(ult_cie, "index", []):
            c = ult_cie.loc[pz]
            desp, fc = c.get("desp_bpd_rpm"), c.get("fecha_corte")
            if pd.notna(desp) and pd.notna(cap) and cap > 0 and abs(desp - cap) / cap > 0.02:
                if pd.notna(act) and pd.notna(fc) and act > fc:
                    filas.append(dict(id_bomba=f"{pz}|ANT|{desp:g}", id_pozo=pz, marca="DESCONOCIDA",
                                      modelo=f"ANTERIOR (cap {desp:g})", cap_bcp_bpd_rpm=desp,
                                      fecha_activacion=pd.NaT, fecha_retiro=act, estado="ANTERIOR_INFERIDA",
                                      fuente="CIERRE"))
                    bit.decision(MOD, f"Bomba anterior reconstruida: Desp del Cierre ({fc:%d/%m/%Y}) = {desp:g} bpd/rpm vs "
                                 f"CAP BCP actual {cap:g} (activada {act:%d/%m/%Y}). Las pruebas anteriores a esa fecha "
                                 f"usarán {desp:g} bpd/rpm.", pz)
                else:
                    bit.aviso(MOD, f"Desp del Cierre ({desp:g}) difiere del CAP BCP del REPORTE ({cap:g}) pero la bomba "
                              "se activó antes del cierre: revisar cuál es correcto.", pz)
    return pd.DataFrame(filas)


def asignar_bomba_a_pruebas(pru: pd.DataFrame, bombas: pd.DataFrame, bit: Bitacora) -> pd.DataFrame:
    """
    CRUCE TEMPORAL: asigna a cada prueba la bomba vigente en su fecha.
      fecha >= activación de la bomba actual  -> 'ACTUAL'               (cap exacta)
      fecha <  activación y hay bomba anterior -> 'ANTERIOR_INFERIDA'    (cap del Cierre)
      sin información                          -> 'SIN_REGISTRO'         (cap = NaN)
    `valida_para_fc_actual` = prueba REAL (tanque/VOX) hecha con la bomba ACTUAL: es la única que puede
    calibrar el Fc de hoy. Las demás solo sirven para validar/entrenar el modelo histórico.
    """
    pru = pru.copy()
    pru["bomba_cap_bpd_rpm"], pru["bomba_estado"] = np.nan, "SIN_REGISTRO"
    if bombas is None or bombas.empty:
        pru["valida_para_fc_actual"] = 0
        return pru
    for pz, g in pru.groupby("id_pozo"):
        b = bombas[bombas["id_pozo"] == pz]
        act = b[b["estado"] == "ACTUAL"]
        ant = b[b["estado"] == "ANTERIOR_INFERIDA"]
        f_act = act["fecha_activacion"].iloc[0] if len(act) else pd.NaT
        for idx, f in g["fecha"].items():
            if len(act) and (pd.isna(f_act) or f >= f_act):
                pru.loc[idx, ["bomba_cap_bpd_rpm", "bomba_estado"]] = [act["cap_bcp_bpd_rpm"].iloc[0], "ACTUAL"]
            elif len(ant):
                pru.loc[idx, ["bomba_cap_bpd_rpm", "bomba_estado"]] = [ant["cap_bcp_bpd_rpm"].iloc[0], "ANTERIOR_INFERIDA"]
    real = pru["fuente"].isin(["TANQUE", "VOX"]) & (pru["es_estimada"] == 0)
    pru["valida_para_fc_actual"] = (real & (pru["bomba_estado"] == "ACTUAL")).astype(int)
    resumen = pru.groupby(["id_pozo", "bomba_estado"]).size().unstack(fill_value=0)
    for pz, fila in resumen.iterrows():
        bit.info(MOD, "Cruce temporal bomba-prueba: " + ", ".join(f"{k}={v}" for k, v in fila.items() if v), pz)
    n_sin = int((pru["bomba_estado"] == "SIN_REGISTRO").sum())
    if n_sin:
        bit.aviso(MOD, f"{n_sin} prueba(s) sin bomba conocida en su fecha (anteriores a la bomba actual y sin dato "
                  "de la anterior): se guardan pero no calibrarán Fc. Puede registrar la bomba en 'bombas_instaladas'.")
    return pru


def _prueba_id(fuente, pz, fecha, nro, rpm) -> str:
    return f"{fuente}|{pz}|{fecha_iso(fecha)}|{'' if pd.isna(nro) else int(nro)}|{'' if pd.isna(rpm) else int(rpm)}"


COLS_PRUEBA = ["id_prueba", "id_pozo", "fecha", "fuente", "es_estimada", "nro_prueba", "duracion_h", "rpm",
               "torque_lbft", "amp", "qt_bpd", "qb_bpd", "qo_bnpd", "qdil_bdnpd", "qw_bapd", "qg_mpcn",
               "rgp_pcn_bn", "bsw_pct", "api_mezcla", "p_cabezal_psi", "p_casing_psi", "temp_f", "pip_psi",
               "fecha_pip", "efic_bcp_frac", "validacion", "potencial_bpd", "comentarios"]


def _finalizar_pruebas(df: pd.DataFrame, fuente: str, estimada: int) -> pd.DataFrame:
    df = df.copy()
    df["fuente"], df["es_estimada"] = fuente, estimada
    for c in COLS_PRUEBA:
        if c not in df.columns:
            df[c] = np.nan if c not in ("validacion", "comentarios") else None
    df = df[df["fecha"].notna()].copy()
    df["id_prueba"] = [_prueba_id(fuente, r.id_pozo, r.fecha, r.nro_prueba, r.rpm) for r in df.itertuples()]
    return df[COLS_PRUEBA].drop_duplicates("id_prueba", keep="last")


def pruebas_desde_tanque(tan: pd.DataFrame, bit: Bitacora) -> pd.DataFrame:
    df = tan.copy()
    if "validacion" in df:
        df["validacion"] = df["validacion"].map(lambda v: None if v is None else str(v).upper())
    # Agua producida derivada (el tanque reporta BBPD y %BSW, no BAPD)
    if {"qb_bpd", "bsw_pct"} <= set(df.columns):
        df["qw_bapd"] = df["qb_bpd"] * df["bsw_pct"] / 100.0
    # Control de calidad 1: torque absurdo (p. ej. 0.3 lb-ft) -> dato sospechoso
    if "torque_lbft" in df:
        malos = df["torque_lbft"].notna() & (df["torque_lbft"] < 10)
        for r in df[malos].itertuples():
            bit.aviso(MOD, f"Prueba tanque {r.fecha:%d/%m/%Y}: torque = {r.torque_lbft:g} lb-ft no es físico "
                      "(¿unidades?). Se descarta ese valor.", r.id_pozo)
        df.loc[malos, "torque_lbft"] = np.nan
    # Control de calidad 2: balance de diluente  BNPD ≈ (BTPD - I.D.) * (1 - BSW)
    if {"qt_bpd", "qdil_bdnpd", "bsw_pct", "qo_bnpd"} <= set(df.columns):
        esp = (df["qt_bpd"] - df["qdil_bdnpd"]) * (1 - df["bsw_pct"] / 100.0)
        dif = ((df["qo_bnpd"] - esp).abs() / esp.replace(0, np.nan))
        malos = dif > 0.15
        if malos.any():
            lista = ", ".join(f"{r.id_pozo} {r.fecha:%d/%m/%y}" for r in df[malos].itertuples())
            bit.aviso(MOD, f"{int(malos.sum())} prueba(s) de tanque no cierran el balance BNPD ≈ (BTPD − I.D.)×(1−BSW) "
                      f"(desvío >15 %): {lista}. Verifique la columna BBPD/BNPD en esos casos.")
    return _finalizar_pruebas(df, "TANQUE", 0)


def pruebas_desde_vox(vox: pd.DataFrame, bit: Bitacora) -> pd.DataFrame:
    df = vox.copy()
    if "validacion" in df:
        df["validacion"] = df["validacion"].map(lambda v: None if v is None else str(v).upper())
    return _finalizar_pruebas(df, "VOX", 0)


def pruebas_desde_cierre(cie: pd.DataFrame) -> pd.DataFrame:
    """Prueba 'Estimada' del Cierre (no es una medición: es_estimada=1)."""
    df = pd.DataFrame({
        "id_pozo": cie["id_pozo"],
        "fecha": cie["fecha_prueba"].where(cie["fecha_prueba"].notna(), cie["fecha_corte"]),
        "qo_bnpd": cie["qo_disp_bpd"], "qw_bapd": cie["qw_disp_bapd"], "qg_mpcn": cie["qg_disp_mpcn"],
        "rgp_pcn_bn": cie["rgp_pcn_bn"], "bsw_pct": cie["ays_pct"], "rpm": cie["rpm"], "pip_psi": cie["pip_psi"],
        "efic_bcp_frac": cie["efic_bcp_frac"], "validacion": cie["tipo_prueba"], "comentarios": cie["comentario"],
        "potencial_bpd": cie["qo_pot_bpd"]})
    return _finalizar_pruebas(df, "CIERRE_ESTIMADA", 1)


def pruebas_desde_reporte(rep: pd.DataFrame) -> pd.DataFrame:
    """Estado actual del REPORTE como 'prueba estimada' (PBA ACTUAL BNPD con RPM/torque actuales)."""
    df = pd.DataFrame({
        "id_pozo": rep["id_pozo"], "fecha": rep["fecha_reporte"], "rpm": rep["rpm_actual"],
        "torque_lbft": rep["torque_lbft"], "amp": rep["amp"], "qo_bnpd": rep["pba_actual_bnpd"],
        "bsw_pct": rep["bsw_pct"], "p_cabezal_psi": rep["p_cabezal_psi"], "temp_f": rep["t_linea_f"],
        "pip_psi": rep["pip_nivel_psi"], "efic_bcp_frac": rep["efic_frac"], "comentarios": rep["comentarios"]})
    return _finalizar_pruebas(df, "REPORTE_ESTIMADA", 1)


def _repartir_id(por_entidad: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """El 'id_pozo' de la fila alimenta a todas las entidades por pozo; se descartan las que solo traen el id."""
    idp = next((d.get("id_pozo") for d in por_entidad.values() if d.get("id_pozo") is not None), None)
    salida: Dict[str, Dict[str, Any]] = {}
    for ent, d in por_entidad.items():
        d = dict(d)
        d["id_pozo"] = idp
        tiene_datos = any(k != "id_pozo" and v is not None and not (isinstance(v, float) and np.isnan(v))
                          and str(v).strip() != "" for k, v in d.items())
        if tiene_datos:
            salida[ent] = d
    return salida


# =====================================================================================
# 6. INGESTOR PRINCIPAL
# =====================================================================================
@dataclass
class ResumenIngesta:
    archivos: List[str] = field(default_factory=list)
    hojas: List[Dict[str, Any]] = field(default_factory=list)
    filas: Dict[str, int] = field(default_factory=dict)
    pozos: List[str] = field(default_factory=list)
    errores: List[str] = field(default_factory=list)
    fecha_reporte: Optional[str] = None


class IngestorExcel:
    """Orquesta lectura -> limpieza -> cruce temporal -> persistencia en SQLite."""

    def __init__(self, db: BaseDatos, bitacora: Optional[Bitacora] = None) -> None:
        self.db = db
        self.bit = bitacora or obtener_bitacora()

    # ------------------------------------------------------------------ importar
    def importar(self, rutas: Iterable[str | Path], fecha_reporte: Any = None) -> ResumenIngesta:
        """
        Importa uno o varios archivos Excel. Cada pestaña se clasifica sola (reporte, cierre, tanque,
        vox, sensor o plantilla manual). Volver a importar el mismo archivo es seguro (idempotente).
        """
        res = ResumenIngesta()
        acum: Dict[str, List[pd.DataFrame]] = {k: [] for k in MAPAS}
        fechas_corte: List[pd.Timestamp] = []
        for ruta in map(Path, rutas):
            try:
                hojas = leer_archivo_crudo(ruta)
            except ErrorIngesta as e:
                self.bit.error(MOD, str(e))
                res.errores.append(str(e))
                continue
            res.archivos.append(ruta.name)
            self.bit.info(MOD, f"Archivo '{ruta.name}': {len(hojas)} pestaña(s): {', '.join(hojas)}")
            for nombre, raw in hojas.items():
                tipo = clasificar_hoja(nombre, raw)
                if tipo is None:
                    self.bit.aviso(MOD, f"Pestaña '{nombre}' ignorada: no se reconoce su tipo.")
                    continue
                try:
                    if tipo.startswith("manual:"):
                        self._importar_hoja_manual(tipo.split(":")[1], raw, nombre, res)
                        continue
                    df, meta = parsear_hoja_nativa(tipo, raw, nombre, self.bit)
                    meta["tipo"] = tipo
                    res.hojas.append(meta)
                    if tipo == "cierre":
                        f = meta["fecha_cabecera"] if meta["fecha_cabecera"] is not None else pd.NaT
                        if pd.isna(f):
                            f = pd.Timestamp.today().normalize()
                            self.bit.aviso(MOD, f"Cierre '{nombre}': no se halló la fecha de corte; se usa hoy ({f:%d/%m/%Y}).")
                        df["fecha_corte"] = f
                        fechas_corte.append(f)
                    acum[tipo].append(df)
                except ErrorIngesta as e:
                    self.bit.error(MOD, str(e))
                    res.errores.append(str(e))

        rep = pd.concat(acum["reporte"], ignore_index=True) if acum["reporte"] else pd.DataFrame()
        cie = pd.concat(acum["cierre"], ignore_index=True) if acum["cierre"] else pd.DataFrame()
        tan = pd.concat(acum["tanque"], ignore_index=True) if acum["tanque"] else pd.DataFrame()
        vox = pd.concat(acum["vox"], ignore_index=True) if acum["vox"] else pd.DataFrame()
        sen = pd.concat(acum["sensor"], ignore_index=True) if acum["sensor"] else pd.DataFrame()

        if not rep.empty:
            f_rep = inferir_fecha_reporte(rep, self.bit, fecha_reporte)
            rep["fecha_reporte"] = f_rep
            res.fecha_reporte = f_rep.strftime("%Y-%m-%d")
            if "efic_frac" in rep:                      # coherencia: bomba nueva sin eficiencia -> se deja NaN
                pass
        self._persistir(rep, cie, tan, vox, sen, res)
        return res

    # ----------------------------------------------------------------- persistir
    def _persistir(self, rep, cie, tan, vox, sen, res: ResumenIngesta) -> None:
        db, bit = self.db, self.bit
        # ---- pozos (unión de todos los archivos)
        ids: Dict[str, Dict[str, Any]] = {}
        for df in (rep, cie, tan, vox, sen):
            if df is None or df.empty:
                continue
            for r in df.itertuples():
                d = ids.setdefault(r.id_pozo, {})
                cod = getattr(r, "codigo_oficial", None)
                if isinstance(cod, str):
                    d["codigo_oficial"] = cod
                ar = getattr(r, "arena", None)
                if isinstance(ar, str):
                    d["arena"] = ar
        for pz, d in sorted(ids.items()):
            db.asegurar_pozo(pz, d.get("codigo_oficial"), d.get("arena"))
        res.pozos = sorted(ids)
        bit.info(MOD, f"Pozos reconocidos ({len(ids)}): {', '.join(res.pozos)}")

        # ---- tablas de estado
        if not rep.empty:
            self._control_calidad_reporte(rep)
            res.filas["reporte_estado"] = db.reemplazar_filas("reporte_estado", rep)
        if not cie.empty:
            res.filas["cierre_mensual"] = db.reemplazar_filas("cierre_mensual", cie)
        if not sen.empty:
            s = sen.drop_duplicates(["id_pozo", "fecha"], keep="last")
            s = s[s["fecha"].notna()]
            res.filas["sensor_fondo"] = db.reemplazar_filas("sensor_fondo", s)

        # ---- bombas y cruce temporal
        bombas = construir_bombas(rep, cie, bit) if not rep.empty else pd.DataFrame()
        if not bombas.empty:
            db.borrar_donde("bombas_instaladas", "fuente IN ('REPORTE','CIERRE')")
            res.filas["bombas_instaladas"] = db.reemplazar_filas("bombas_instaladas", bombas)
            self._prellenar_catalogo(bombas)

        partes = []
        if not tan.empty:
            partes.append(pruebas_desde_tanque(tan, bit))
        if not vox.empty:
            partes.append(pruebas_desde_vox(vox, bit))
        if not cie.empty:
            partes.append(pruebas_desde_cierre(cie))
        if not rep.empty:
            partes.append(pruebas_desde_reporte(rep))
        if partes:
            pru = pd.concat(partes, ignore_index=True)
            if bombas.empty:                                    # reimportación parcial: usar bombas ya guardadas
                bombas = db.leer_tabla("bombas_instaladas")
                for c in ("fecha_activacion", "fecha_retiro"):
                    bombas[c] = pd.to_datetime(bombas[c], errors="coerce")
            pru["fecha"] = pd.to_datetime(pru["fecha"])
            pru = asignar_bomba_a_pruebas(pru, bombas, bit)
            res.filas["pruebas_pozo"] = db.reemplazar_filas("pruebas_pozo", pru)

        self._prellenar_manuales(rep, cie, vox)
        bit.decision(MOD, "Ingesta completada: " + ", ".join(f"{k}={v}" for k, v in res.filas.items()))

    def _control_calidad_reporte(self, rep: pd.DataFrame) -> None:
        """Detecta datos operacionales idénticos en pozos distintos (típico de celdas copiadas)."""
        if not {"torque_lbft", "amp"} <= set(rep.columns):
            return
        ult = rep.sort_values("fecha_reporte").groupby("id_pozo").tail(1)
        dup = ult[ult.duplicated(["torque_lbft", "amp"], keep=False) & ult["torque_lbft"].notna()]
        for (t, a), g in dup.groupby(["torque_lbft", "amp"]):
            self.bit.aviso(MOD, f"REPORTE: {', '.join(g['id_pozo'])} tienen el MISMO torque ({t:g} lb·ft) y AMP ({a:g}); "
                           "podría ser un valor copiado. Verifique antes de usarlo en la restricción de torque.")

    # ------------------------------------------------------- prellenado de manuales
    def _prellenar_catalogo(self, bombas: pd.DataFrame) -> None:
        for r in bombas[bombas["estado"] == "ACTUAL"].itertuples():
            if isinstance(r.marca, str) and isinstance(r.modelo, str) and pd.notna(r.cap_bcp_bpd_rpm):
                llenos = self.db.prellenar_si_vacio(
                    "catalogo_bomba", {"marca": r.marca.upper(), "modelo": r.modelo.upper()},
                    {"desplazamiento_bpd_rpm": r.cap_bcp_bpd_rpm}, origen="REPORTE")
                if llenos:
                    cc = round(float(r.cap_bcp_bpd_rpm) * 158987.3 / 1440.0, 1)
                    self.db.prellenar_si_vacio("catalogo_bomba", {"marca": r.marca.upper(), "modelo": r.modelo.upper()},
                                               {"desplazamiento_cc_rev": cc}, origen="CALCULADO")
                    self.bit.info(MOD, f"Catálogo: {r.marca} {r.modelo} precargado con desplazamiento {r.cap_bcp_bpd_rpm:g} "
                                  "bpd/rpm. FALTA: ΔP máx. del estator, torque máx., RPM máx. (ingresar de la ficha técnica).")

    def _prellenar_manuales(self, rep: pd.DataFrame, cie: pd.DataFrame, vox: pd.DataFrame) -> None:
        """Rellena (sin pisar lo escrito por el usuario) lo que ya se sabe desde los Excel."""
        db, bit = self.db, self.bit
        pvt = db.listar_pvt_lab()
        tyac_arena: Dict[str, float] = {}
        for r in pvt.itertuples():
            if isinstance(r.arena, str) and pd.notna(r.tyac_f):
                tyac_arena.setdefault(normalizar_texto(r.arena), float(r.tyac_f))
        ult_rep = rep.sort_values("fecha_reporte").groupby("id_pozo").tail(1).set_index("id_pozo") if not rep.empty else pd.DataFrame()
        ult_cie = cie.sort_values("fecha_corte").groupby("id_pozo").tail(1).set_index("id_pozo") if not cie.empty else pd.DataFrame()
        ult_vox = vox.sort_values("fecha").groupby("id_pozo").tail(1).set_index("id_pozo") if not vox.empty else pd.DataFrame()
        for pz in db.listar_pozos()["id_pozo"]:
            geo: Dict[str, Any] = {}
            if pz in ult_rep.index:
                geo["tcabezal_f"] = ult_rep.at[pz, "t_linea_f"]
                geo["tvd_bomba_ft"] = ult_rep.at[pz, "prof_bb_tvd_ft"]
            if pz in ult_cie.index:
                geo["presion_estatica_psi"] = ult_cie.at[pz, "p_estatica_psi"]
            elif pz in ult_rep.index:
                geo["presion_estatica_psi"] = ult_rep.at[pz, "p_yac_psi"]
            arena = db.arena_de(pz)
            if arena and normalizar_texto(arena) in tyac_arena:
                geo["tyac_f"] = tyac_arena[normalizar_texto(arena)]
            llenos = db.prellenar_si_vacio("geometria_pozo", {"id_pozo": pz}, geo, origen="PRELLENADO")
            if llenos:
                bit.info(MOD, "Geometría prellenada desde los Excel/PVT: " + ", ".join(llenos), pz)
            flu: Dict[str, Any] = {}
            if pz in ult_vox.index and pd.notna(ult_vox.at[pz, "qdil_bdnpd"]):
                flu["caudal_diluente_bpd"] = ult_vox.at[pz, "qdil_bdnpd"]
            llenos = db.prellenar_si_vacio("fluidos_pozo", {"id_pozo": pz}, flu, origen="PRELLENADO")
            if llenos:
                bit.info(MOD, "Fluidos prellenados desde VOX: " + ", ".join(llenos), pz)

    # ------------------------------------------------- hojas manuales (plantilla)
    def _importar_hoja_manual(self, destino: str, raw: pd.DataFrame, nombre: str, res: ResumenIngesta) -> None:
        raw = raw.dropna(how="all").reset_index(drop=True)
        if raw.empty:
            return
        enc = [normalizar_texto(v).replace("_", " ") for v in raw.iloc[0].tolist()]
        datos = raw.iloc[1:].reset_index(drop=True)
        datos.columns = enc
        n_ok = n_err = 0
        if destino == "pvt_puntos":
            n_ok, n_err = self._manual_puntos(datos)
        else:
            if destino == "pozos":
                columnas = self._tabla_alias_por_pozo()
            else:
                columnas = {normalizar_texto(c.clave).replace("_", " "): (destino, c.clave)
                            for c in ENTIDADES[destino].campos}
            for _, fila in datos.iterrows():
                primera = normalizar_texto(fila.iloc[0])
                if primera.startswith("▼") or primera.startswith("EJEMPLO") or primera == "":
                    continue
                por_entidad: Dict[str, Dict[str, Any]] = {}
                for col, val in fila.items():
                    if col in columnas:
                        ent, clave = columnas[col]
                        por_entidad.setdefault(ent, {})[clave] = val
                if destino == "pozos":
                    por_entidad = _repartir_id(por_entidad)
                for ent, d in por_entidad.items():
                    ok, errs = self.db.guardar_manual(ent, d, origen="EXCEL")
                    if errs:
                        n_err += 1
                        for e in errs:
                            self.bit.aviso(MOD, f"Hoja '{nombre}' fila '{primera}': {e}")
                    n_ok += 1 if ok else 0
        self.bit.info(MOD, f"Hoja manual '{nombre}' ({destino}): {n_ok} registros guardados, {n_err} con observaciones.")
        res.filas[f"manual:{destino}"] = n_ok

    @staticmethod
    def _tabla_alias_por_pozo() -> Dict[str, Tuple[str, str]]:
        """Nombre de columna normalizado -> (entidad, campo) para hojas de geometría/fluidos por pozo."""
        alias_extra = {
            "PRESION ESTATICA PSI": ("geometria_pozo", "presion_estatica_psi"),
            "ESPESOR ARENA NETA FT": ("geometria_pozo", "espesor_neto_ft"),
            "PERMEABILIDAD KH MD": ("geometria_pozo", "kh_md"), "PERMEABILIDAD KV MD": ("geometria_pozo", "kv_md"),
            "PROFUNDIDAD MD ARENA FT": ("geometria_pozo", "md_arena_ft"),
            "PROFUNDIDAD TVD ARENA FT": ("geometria_pozo", "tvd_arena_ft"),
            "PROFUNDIDAD MD BOMBA FT": ("geometria_pozo", "md_bomba_ft"),
            "PROFUNDIDAD TVD BOMBA FT": ("geometria_pozo", "tvd_bomba_ft"),
            "DIAMETRO TUBING IN": ("geometria_pozo", "diametro_interno_tubing_in"),
            "GRADO CABILLA API": ("geometria_pozo", "grado_cabilla"),
            "TORQUE MAXIMO CABILLA FT LBS": ("geometria_pozo", "torque_max_cabilla_ftlb"),
            "TEMPERATURA YACIMIENTO F": ("geometria_pozo", "tyac_f"),
            "TEMPERATURA CABEZAL F": ("geometria_pozo", "tcabezal_f"),
            "GRAVEDAD API LAB": ("fluidos_pozo", "api_crudo"), "GRAVEDAD API": ("fluidos_pozo", "api_crudo"),
            "GRAVEDAD ESPECIFICA GAS": ("fluidos_pozo", "sgg"), "GRAVEDAD ESPECIFICA AGUA": ("fluidos_pozo", "sgw"),
            "SALINIDAD AGUA PPM": ("fluidos_pozo", "salinidad_ppm"), "CAUDAL DILUENTE BPD": ("fluidos_pozo", "caudal_diluente_bpd"),
        }
        out: Dict[str, Tuple[str, str]] = {}
        for nom in ("geometria_pozo", "fluidos_pozo"):
            for c in ENTIDADES[nom].campos:
                out[normalizar_texto(c.clave).replace("_", " ")] = (nom, c.clave)
        out["ID POZO"] = ("geometria_pozo", "id_pozo")
        out.update({k: v for k, v in alias_extra.items()})
        return out

    def _manual_puntos(self, datos: pd.DataFrame) -> Tuple[int, int]:
        n_ok = n_err = 0
        cols = ["id muestra", "tipo", "temp f", "presion psi", "visc cp", "vol rel", "funcion y", "densidad gcc", "co 1 psi"]
        nombres = ["id_muestra", "tipo", "temp_f", "presion_psi", "visc_cp", "vol_rel", "funcion_y", "densidad_gcc", "co_1_psi"]
        presentes = {c: n for c, n in zip(cols, nombres) if c in datos.columns}
        filas = []
        for _, f in datos.iterrows():
            idm = str(f.get("id muestra") or "").strip()
            if not idm or normalizar_texto(idm).startswith(("▼", "EJEMPLO")):
                continue
            d = {presentes[c]: f.get(c) for c in presentes}
            d["id_muestra"] = idm
            d["tipo"] = normalizar_texto(d.get("tipo"))
            for k in nombres[2:]:
                if k in d:
                    d[k] = parsear_numero(d[k])
            filas.append(d)
        if not filas:
            return 0, 0
        df = pd.DataFrame(filas)
        for idm, g in df.groupby("id_muestra"):
            cab, _ = self.db.leer_pvt_lab(idm)
            if cab is None:
                self.bit.aviso(MOD, f"Puntos PVT de '{idm}' ignorados: primero cargue la cabecera en 'PVT_Lab_Cabecera'.")
                n_err += 1
                continue
            self.db.borrar_donde("pvt_lab_puntos", "id_muestra=?", (idm,))
            self.db.reemplazar_filas("pvt_lab_puntos", g)
            n_ok += len(g)
        return n_ok, n_err


# =====================================================================================
# 7. PLANTILLA EXCEL PARA DATOS MANUALES (se genera desde la especificación única)
# =====================================================================================
def exportar_plantilla_manual(ruta: str | Path, db: Optional[BaseDatos] = None) -> Path:
    """
    Crea 'Plantilla_Datos_Manuales.xlsx' con una pestaña por entidad. Fila 1 = nombres de campo (no
    cambiar), fila 2 = formato/unidad/rango, fila 3 = ejemplo, desde la fila 4 los datos (se precargan
    los ya existentes en la base de datos). Color del encabezado: rojo = obligatorio, ámbar =
    recomendado, gris = opcional. Se vuelve a importar con `IngestorExcel.importar([...])`.
    """
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    colores = {"OBLIGATORIO": "F4B6B6", "RECOMENDADO": "FFE08A", "OPCIONAL": "E3E3E3"}
    hojas = [("Catalogo_Bombas", "catalogo_bomba"), ("Geometria_Pozos", "geometria_pozo"),
             ("Fluidos_Pozos", "fluidos_pozo"), ("PVT_Lab_Cabecera", "pvt_lab")]
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "LEEME"
    leeme = [
        "PLANTILLA DE DATOS MANUALES - Optimizador Nodal BCP (demo field)",
        "",
        "• Fila 1: nombres de campo (NO modificar).  Fila 2: formato/unidad/rango.  Fila 3: ejemplo.  Datos desde la fila 4.",
        "• Encabezado ROJO = obligatorio para calcular; ÁMBAR = recomendado; GRIS = opcional.",
        "• Números: se aceptan '2,83', '2.83' y miles con punto ('1.500') en profundidades/permeabilidades.",
        "• Pozos: formato DEMO-05.  No deje filas de ejemplo con datos reales mezclados.",
        "• Al terminar guarde el archivo e impórtelo desde la pestaña 'Ingesta y Base de Datos' (o con el módulo de ingesta).",
        "• Los datos ya guardados en la base de datos aparecen precargados; solo complete lo que falta.",
        "• PVT_Lab_Puntos: puntos de viscosidad (tipo MUERTO: temp_f+visc_cp; VIVO: temp_f+presion_psi+visc_cp; "
        "ECC: presion_psi, vol_rel, funcion_y, densidad_gcc, co_1_psi). La cabecera debe existir antes.",
    ]
    for i, t in enumerate(leeme, 1):
        ws0.cell(row=i, column=1, value=t)
    ws0["A1"].font = Font(bold=True, size=13)
    ws0.column_dimensions["A"].width = 120

    for titulo_hoja, ent in hojas:
        spec = ENTIDADES[ent]
        ws = wb.create_sheet(titulo_hoja)
        for j, c in enumerate(spec.campos, 1):
            h = ws.cell(row=1, column=j, value=c.clave)
            h.font = Font(bold=True)
            h.fill = PatternFill("solid", fgColor=colores[c.requerido])
            h.alignment = Alignment(wrap_text=True, vertical="center")
            if c.ayuda or c.etiqueta:
                h.comment = Comment(f"{c.etiqueta}\n{c.ayuda}", "Optimizador Nodal")
            fmt = ws.cell(row=2, column=j, value=("▼ " if j == 1 else "") + f"{c.formato}")
            fmt.font = Font(italic=True, size=9, color="555555")
            fmt.alignment = Alignment(wrap_text=True, vertical="top")
            ej = ws.cell(row=3, column=j, value=("EJEMPLO " + c.ejemplo) if j == 1 else c.ejemplo)
            ej.font = Font(color="888888")
            ws.column_dimensions[get_column_letter(j)].width = max(16, min(34, len(c.clave) + 4))
            if c.tipo == "opcion":
                dv = DataValidation(type="list", formula1='"' + ",".join(c.opciones) + '"', allow_blank=True)
                ws.add_data_validation(dv)
                dv.add(f"{get_column_letter(j)}4:{get_column_letter(j)}300")
        ws.row_dimensions[2].height = 42
        ws.freeze_panes = "A4"
        # Precarga de lo existente
        if db is not None:
            if ent in ("geometria_pozo", "fluidos_pozo"):
                base = [dict(id_pozo=p) for p in db.listar_pozos()["id_pozo"]]
                for i, b in enumerate(base, 4):
                    reg = db.leer_manual(ent, b, aplicar_defectos=False) or b
                    for j, c in enumerate(spec.campos, 1):
                        v = reg.get(c.clave)
                        if v is not None:
                            ws.cell(row=i, column=j, value=v)
            else:
                dfm = db.listar_manual(ent) if ent != "pvt_lab" else db.listar_pvt_lab()
                for i, (_, r) in enumerate(dfm.iterrows(), 4):
                    for j, c in enumerate(spec.campos, 1):
                        v = r.get(c.clave)
                        if v is not None and not (isinstance(v, float) and np.isnan(v)):
                            ws.cell(row=i, column=j, value=v)
    # Hoja de puntos PVT
    wsp = wb.create_sheet("PVT_Lab_Puntos")
    cab = ["id_muestra", "tipo", "temp_f", "presion_psi", "visc_cp", "vol_rel", "funcion_y", "densidad_gcc", "co_1_psi"]
    for j, c in enumerate(cab, 1):
        wsp.cell(row=1, column=j, value=c).font = Font(bold=True)
        wsp.column_dimensions[get_column_letter(j)].width = 16
    wsp.cell(row=2, column=1, value="▼ tipo: MUERTO / VIVO / ECC ; temp °F ; presión psia ; viscosidad cP")
    wsp.cell(row=3, column=1, value="EJEMPLO DEMO-A")
    wsp.cell(row=3, column=2, value="VIVO")
    wsp.cell(row=3, column=3, value=150)
    wsp.cell(row=3, column=4, value=2400)
    wsp.cell(row=3, column=5, value=3749)
    if db is not None:
        for i, (_, r) in enumerate(db.leer_tabla("pvt_lab_puntos", orden="id_muestra, tipo, temp_f, presion_psi").iterrows(), 4):
            for j, c in enumerate(cab, 1):
                v = r.get(c)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    wsp.cell(row=i, column=j, value=v)
    wsp.freeze_panes = "A4"
    ruta = Path(ruta)
    wb.save(ruta)
    return ruta


# =====================================================================================
# 8. LÍNEA DE COMANDOS
# =====================================================================================
def _main(argv: List[str]) -> int:
    db_ruta = None
    if "--db" in argv:
        i = argv.index("--db")
        db_ruta = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    bd = BaseDatos(db_ruta)
    if "--plantilla" in argv:
        i = argv.index("--plantilla")
        salida = exportar_plantilla_manual(argv[i + 1], bd)
        print(f"Plantilla generada: {salida}")
        return 0
    rutas = [a for a in argv if not a.startswith("--")]
    if not rutas:
        print(__doc__)
        return 1
    res = IngestorExcel(bd).importar(rutas)
    print(f"\nPozos: {', '.join(res.pozos)}\nFilas guardadas: {res.filas}\nFecha REPORTE: {res.fecha_reporte}")
    if res.errores:
        print("ERRORES:", *res.errores, sep="\n  ")
    print("\n--- Bitácora ---")
    print(obtener_bitacora().a_texto(nivel_min="INFO"))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
