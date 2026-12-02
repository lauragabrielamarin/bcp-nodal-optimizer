# -*- coding: utf-8 -*-
"""
informe_pdf.py
==============
Genera el INFORME PDF de todos los pozos (ReportLab + Matplotlib; funciona sin ventanas).

ESTRUCTURA 
  Portada y resumen de todos los pozos
  Parte 1  Datos cargados          bombas, geometría, PVT y datos operativos, con su procedencia (DATO / ASUMIDO)
  Parte 2  Cálculos                ecuaciones impresas + resultados intermedios de cada pozo con los datos empleados
  Parte 3  Gráficos                nodal (oferta vs demanda), IPR vs operación de la bomba, ΔP y torque vs RPM
  Parte 4  Optimización            RPM y Qo máximo con los candados, escenarios de PIP mínima
  Parte 5  Sensibilidades          ranking de variables operables en campo que más afectan el Qo
  Anexos   Notas del analista, parámetros de configuración usados, advertencias de verificación

Las ecuaciones se dibujan con el motor de fórmulas de Matplotlib (no necesita LaTeX instalado). Los textos usan DejaVu Sans
(viene con Matplotlib) para que se impriman bien Δ, ≥, μ, φ, →.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from analisis_extra import COL, ResultadoSensibilidad, curvas_nodales, dibujar_nodal, dibujar_tornado, ranking_global

VERSION_INFORME = "1.0"
ANCHO_UTIL = A4[0] - 3.2 * cm


# -------------------------------------------------------------------------------------
# fuentes y estilos
# -------------------------------------------------------------------------------------
def _registrar_fuentes() -> str:
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    try:
        pdfmetrics.registerFont(TTFont("DJV", str(base / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DJV-B", str(base / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont("DJV-I", str(base / "DejaVuSans-Oblique.ttf")))
        pdfmetrics.registerFontFamily("DJV", normal="DJV", bold="DJV-B", italic="DJV-I", boldItalic="DJV-B")
        return "DJV"
    except Exception:
        return "Helvetica"


FUENTE = _registrar_fuentes()


def _estilos() -> Dict[str, ParagraphStyle]:
    ss = getSampleStyleSheet()
    f = FUENTE
    fb = f + "-B" if f == "DJV" else "Helvetica-Bold"
    return dict(
        titulo=ParagraphStyle("t", parent=ss["Title"], fontName=fb, fontSize=22, leading=26, textColor=colors.HexColor("#1565c0")),
        sub=ParagraphStyle("s", parent=ss["Normal"], fontName=f, fontSize=11, leading=14, textColor=colors.HexColor("#546e7a"), alignment=TA_CENTER),
        h1=ParagraphStyle("h1", parent=ss["Heading1"], fontName=fb, fontSize=16, leading=20, textColor=colors.HexColor("#1565c0"), spaceBefore=6, spaceAfter=6),
        h2=ParagraphStyle("h2", parent=ss["Heading2"], fontName=fb, fontSize=12.5, leading=16, textColor=colors.HexColor("#263238"), spaceBefore=8, spaceAfter=4),
        h3=ParagraphStyle("h3", parent=ss["Heading3"], fontName=fb, fontSize=10.5, leading=13, textColor=colors.HexColor("#37474f"), spaceBefore=6, spaceAfter=2),
        p=ParagraphStyle("p", parent=ss["Normal"], fontName=f, fontSize=9, leading=12),
        peq=ParagraphStyle("peq", parent=ss["Normal"], fontName=f, fontSize=7.5, leading=9.5),
        nota=ParagraphStyle("n", parent=ss["Normal"], fontName=f, fontSize=8, leading=10.5, textColor=colors.HexColor("#546e7a")),
        celda=ParagraphStyle("c", parent=ss["Normal"], fontName=f, fontSize=7.5, leading=9),
        celdab=ParagraphStyle("cb", parent=ss["Normal"], fontName=fb, fontSize=7.5, leading=9, textColor=colors.white),
    )


ST = _estilos()


def _esc(t: Any) -> str:
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt(v: Any, nd: int = 1, vacio: str = "—") -> str:
    try:
        x = float(v)
        return vacio if not np.isfinite(x) else f"{x:,.{nd}f}".replace(",", " ") if abs(x) >= 10000 else f"{x:.{nd}f}"
    except (TypeError, ValueError):
        return vacio if v is None else str(v)


def tabla(filas: List[List[Any]], anchos: Optional[List[float]] = None, encabezado: bool = True, zebra: bool = True,
          colores: Optional[Dict[tuple, Any]] = None) -> Table:
    data = []
    for i, f in enumerate(filas):
        stl = ST["celdab"] if (encabezado and i == 0) else ST["celda"]
        data.append([c if not isinstance(c, (str, int, float, type(None))) else Paragraph(_esc("—" if c is None else c), stl) for c in f])
    t = Table(data, colWidths=anchos, repeatRows=1 if encabezado else 0)
    est = [("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#b0bec5")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if encabezado:
        est.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565c0")))
    if zebra:
        for i in range(1 if encabezado else 0, len(data)):
            if i % 2 == 0:
                est.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f5f7f8")))
    for pos, c in (colores or {}).items():
        est.append(("BACKGROUND", pos, pos, c))
    t.setStyle(TableStyle(est))
    return t


def _png(fig: Figure, dpi: int = 150) -> io.BytesIO:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    b.seek(0)
    return b


def _imagen(fig: Figure, ancho: float = ANCHO_UTIL, dpi: int = 150) -> Image:
    b = _png(fig, dpi)
    from PIL import Image as PI
    w, h = PI.open(b).size
    b.seek(0)
    return Image(b, width=ancho, height=ancho * h / w)


def ecuacion(latex: str, tam: int = 15, ancho_max: float = ANCHO_UTIL) -> Image:
    fig = Figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${latex}$", fontsize=tam)
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=200, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
    b.seek(0)
    from PIL import Image as PI
    w, h = PI.open(b).size
    b.seek(0)
    k = 0.72 * 72 / 200                         # tamaño natural en puntos (200 dpi → 72 pt/in) algo reducido
    wp, hp = w * k * 1.0, h * k * 1.0
    if wp > ancho_max:
        hp, wp = hp * ancho_max / wp, ancho_max
    return Image(b, width=wp, height=hp, hAlign="LEFT")


# -------------------------------------------------------------------------------------
# contenido fijo: ecuaciones
# -------------------------------------------------------------------------------------
ECUACIONES = [
    ("Caudal de la bomba (desplazamiento positivo)",
     [r"q_{bomba} = F_c \cdot cap \cdot RPM"],
     "cap = desplazamiento nominal (bpd/RPM) de la ficha; F_c = eficiencia volumétrica calibrada con pruebas del pozo."),
    ("Caudal de petróleo de tanque",
     [r"Q_o = \frac{q_{bomba} - q_{dil}}{B_o + WOR}, \quad WOR = \frac{f_w}{1-f_w}"],
     "q_dil = diluente inyectado al fondo; B_o a la presión de succión; f_w = corte de agua (BSW)."),
    ("IPR compuesta (oferta del yacimiento)",
     [r"q = J\,(P^* - P_{wf}) \quad (P_{wf} \geq P_b)",
      r"q = q_b + q_v \left[1 - V x - (1-V)x^2\right]^{n}, \quad x = \frac{P_{wf}}{P_b}, \quad q_v = \frac{J\,P_b}{2-V} \quad (P_{wf} < P_b)"],
     "Con V = 0.2 y n = 1 equivale a Vogel. Forma Bendakhlia-Aziz tomada de la tesis de Orocual (artículo original SPE 19823 sin verificar)."),
    ("IP por Vogel con los datos del Cierre mensual (método de la empresa)",
     [r"Q_{o,max} = \frac{Q_o}{1 - 0.2\,x - 0.8\,x^2}, \quad x = \frac{PIP}{P^*}, \quad J = \frac{1.8\,Q_{o,max}}{P^*}"],
     "Q_o = producción disponible (col. E), PIP (col. R), P* (col. S). Reproduce exactamente las columnas «Qo max» y «Potencial» del cierre."),
    ("IP de pozo horizontal (Joshi, 1988)",
     [r"J = \frac{0.00708\,K_h\,h}{\mu\,B_o\left[\ln\frac{a+\sqrt{a^2-(L/2)^2}}{L/2} + \frac{\beta h}{L}\ln\frac{\beta h}{r_w(\beta+1)}\right]}, \quad \beta = \sqrt{K_h/K_v}"],
     "Se usa cuando están cargados L, h, K_h y K_v; si no, la app usa el IP por Vogel del Cierre."),
    ("Presión de succión y de fondo",
     [r"PIP = P_{wf} - \rho_{res}\,(0.4335)\,(TVD_{arena} - TVD_{bomba})"],
     "0.4335 psi/ft por g/cm³. Si la bomba está sobre la arena, PIP < P_wf."),
    ("Viscosidad de la emulsión agua en petróleo (Pal & Rhodes, 1989)",
     [r"\mu_r = \left[1 + \frac{\phi/\phi_{100}}{1.187 - \phi/\phi_{100}}\right]^{2.492}, \quad \mu_{emulsion} = \mu_o\,\mu_r"],
     "φ = fracción de agua; φ_100 = fracción donde μ_r = 100 (depende del sistema; el valor usado NO está medido for this field)."),
    ("Viscosidad de la mezcla crudo + diluente (Lederer)",
     [r"\ln\mu_m = \frac{x_o}{x_o+\alpha x_d}\ln\mu_o + \frac{\alpha x_d}{x_o+\alpha x_d}\ln\mu_d"],
     "x = fracción volumétrica; α de Shu (1984), sin verificar contra el artículo original."),
    ("Presión de descarga (curva de salida, VLP)",
     [r"P_{desc} = P_{wh} + \sum_i \left(\Delta P_{fric,i} + \Delta P_{hid,i}\right), \quad \Delta P_{hid} = \rho\,(0.4335)\,\Delta TVD"],
     "Integración en 30 segmentos desde el cabezal hasta la bomba, con propiedades a la P y T de cada segmento."),
    ("Fricción en el anular tubing-cabilla (laminar, concéntrico)",
     [r"\frac{dP}{dL} = \frac{128\,\mu\,Q}{\pi\left[(D^4 - d^4) - \dfrac{(D^2-d^2)^2}{\ln(D/d)}\right]}"],
     "D = diámetro interno del tubing; d = diámetro de la cabilla. Si Re > 2100 se usa Blasius. Multiplicador configurable."),
    ("ΔP de la bomba y torque",
     [r"\Delta P_{bomba} = P_{desc} - PIP",
      r"T_{hid} = \frac{\Delta P_{bomba}\;V_{rev}\;(8.0937\times10^{-4})}{\eta}, \qquad T_{total} = T_{hid} + k\,T_{visc}",
      r"T_{visc} = \frac{4\pi\,\omega\,R_1^2 R_2^2}{R_2^2 - R_1^2}\int\mu\,dL"],
     "V_rev en cm³/rev; η = eficiencia mecánica; k se calibra con el torque medido. El «torque viscoso» incluye lo que no es hidráulico: "
     "su escalamiento con las RPM es una suposición no verificada."),
    ("Calibración del factor Fc",
     [r"F_c = \frac{q_{medido}}{cap \cdot RPM}"],
     "Ruta A: última prueba física. Ruta B: producción del REPORTE. Bomba nueva sin prueba: Fc inicial de configuración."),
]


# -------------------------------------------------------------------------------------
# constructores de secciones
# -------------------------------------------------------------------------------------
def _pie(canvas, doc):
    canvas.saveState()
    canvas.setFont(FUENTE, 7)
    canvas.setFillColor(colors.HexColor("#78909c"))
    canvas.drawString(1.6 * cm, 1.0 * cm, "Optimizador Nodal BCP · Extra-heavy oil field")
    canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Página {doc.page}")
    canvas.restoreState()


def _celdas_origen(sv, entidad: str, clave: Dict[str, Any], campo: str) -> str:
    try:
        reg = sv.db.leer_manual(entidad, clave, aplicar_defectos=False)
        if reg and reg.get(campo) is not None:
            return f"DATO ({reg.get('origen', '?')})"
    except Exception:
        pass
    return "ASUMIDO / de otra fuente"


def _portada(sv, an_por_pozo: Dict[str, Any], fecha: str) -> List[Any]:
    out: List[Any] = [Spacer(1, 3 * cm), Paragraph("Informe de análisis nodal y optimización de RPM", ST["titulo"]),
                      Paragraph("Pozos con bombeo de cavidades progresivas (BCP) · Extra-heavy oil field", ST["sub"]),
                      Spacer(1, 0.4 * cm), Paragraph(f"Generated on {fecha} · versión del informe {VERSION_INFORME}", ST["sub"]),
                      Spacer(1, 1.2 * cm)]
    filas = [["Pozo", "Arena", "Bomba", "Fc", "RPM act.", "RPM ópt.", "Qo act.", "Qo ópt.", "Estado"]]
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        b = sv.db.bomba_actual(pz) or {}
        f = [pz, sv.db.arena_de(pz) or "—", f"{b.get('marca', '—')} {b.get('modelo', '')}".strip(), "—", "—", "—", "—", "—", "sin analizar"]
        if an is not None:
            f[8] = {"OK": "OK", "DATOS_INSUFICIENTES": "faltan datos", "ERROR": "error"}.get(an.estado, an.estado)
            if an.fc is not None:
                f[3] = fmt(an.fc.fc, 2)
            if an.opt is not None:
                f[4], f[5] = fmt(an.opt.rpm_actual, 0), fmt(an.opt.rpm_optima, 0)
                f[6], f[7] = fmt(an.opt.qo_actual, 0), fmt(an.opt.qo_optimo, 0)
                if an.opt.estado == "SIN_SOLUCION_SEGURA":
                    f[8] = "sin solución segura"
                elif not an.opt.completo:
                    f[8] = "incompleto"
        filas.append(f)
    out.append(tabla(filas, [1.5 * cm, 2.3 * cm, 3.4 * cm, 1.2 * cm, 1.5 * cm, 1.5 * cm, 1.4 * cm, 1.4 * cm, 2.4 * cm]))
    out += [Spacer(1, 0.8 * cm), Paragraph(
        "<b>Cómo leer este informe.</b> Cada dato aparece marcado como DATO (user-loaded desde los reportes, formularios o laboratorio) o "
        "ASUMIDO (no había dato y el programa usó un valor por defecto: debe verificarse). Los resultados del optimizador son una "
        "recomendación calculada con un modelo; los candados sin dato se marcan «no evaluado» y el resultado se declara incompleto. "
        "Antes de aplicar cualquier cambio de RPM en campo, contraste con el ingeniero responsable.", ST["p"]), PageBreak()]
    return out


def _parte1(sv, an_por_pozo: Dict[str, Any]) -> List[Any]:
    out: List[Any] = [Paragraph("Parte 1 · Datos cargados", ST["h1"])]
    # 1.1 bombas del catálogo
    out.append(Paragraph("1.1 Catálogo de bombas", ST["h2"]))
    try:
        cat = sv.db.listar_manual("catalogo_bomba")
    except Exception:
        cat = pd.DataFrame()
    if len(cat):
        filas = [["Marca", "Modelo", "Desplaz. (bpd/rpm)", "cm³/rev", "ΔP máx. (psi)", "Torque máx. (ft·lb)", "RPM mín–máx", "Origen / notas"]]
        for _, r in cat.iterrows():
            filas.append([r.get("marca"), r.get("modelo"), fmt(r.get("desplazamiento_bpd_rpm"), 2), fmt(r.get("desplazamiento_cc_rev"), 0),
                          fmt(r.get("delta_p_max_psi"), 0), fmt(r.get("torque_max_bomba_ftlb"), 0),
                          f"{fmt(r.get('rpm_min'), 0)}–{fmt(r.get('rpm_max'), 0)}", f"{r.get('origen', '')} · {r.get('notas') or ''}"])
        out.append(tabla(filas, [1.9 * cm, 1.7 * cm, 1.6 * cm, 1.3 * cm, 1.5 * cm, 1.6 * cm, 1.7 * cm, 5.7 * cm]))
    else:
        out.append(Paragraph("No hay bombas en el catálogo.", ST["p"]))
    # 1.2 geometría y datos por pozo
    out.append(Paragraph("1.2 Geometría y datos operativos por pozo", ST["h2"]))
    filas = [["Pozo", "P* (psi)", "Tyac (°F)", "Tcab (°F)", "Pwh (psi)", "TVD bomba", "MD bomba", "TVD arena", "ID tubing", "Cabilla", "L (ft)", "h (ft)", "Kh (md)", "Kv (md)"]]
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        if an is None or an.pozo is None:
            filas.append([pz] + ["sin datos"] + [""] * 12)
            continue
        p, g = an.pozo.par, an.pozo.par.geo or {}
        filas.append([pz, fmt(p.p_est, 0), fmt(p.tyac, 0), fmt(p.tcab, 0), fmt(p.pwh, 0), fmt(p.tvd_bomba, 0), fmt(p.md_bomba, 0), fmt(p.tvd_arena, 0),
                      fmt(p.d_tub_in, 3), fmt(p.d_cab_in, 2), fmt(g.get("longitud_horizontal_ft"), 0), fmt(g.get("espesor_neto_ft"), 0),
                      fmt(g.get("kh_md"), 0), fmt(g.get("kv_md"), 0)])
    w = ANCHO_UTIL / 14
    out.append(tabla(filas, [w] * 14))
    out.append(Paragraph("Origen de cada dato de geometría (DATO = user-saved; ASUMIDO = defecto o de otra tabla):", ST["nota"]))
    campos = [("diametro_interno_tubing_in", "ID tubing"), ("diametro_cabilla_in", "Cabilla"), ("tvd_arena_ft", "TVD arena"), ("kh_md", "Kh"), ("kv_md", "Kv"),
              ("longitud_horizontal_ft", "L"), ("espesor_neto_ft", "h"), ("torque_max_cabilla_ftlb", "Torque cabilla")]
    filas = [["Pozo"] + [c[1] for c in campos]]
    for pz in sv.pozos():
        filas.append([pz] + [_celdas_origen(sv, "geometria_pozo", {"id_pozo": pz}, c[0]) for c in campos])
    out.append(tabla(filas, [1.4 * cm] + [(ANCHO_UTIL - 1.4 * cm) / len(campos)] * len(campos)))
    # 1.3 bomba instalada y operación
    out.append(Paragraph("1.3 Bomba instalada y datos del REPORTE / Cierre", ST["h2"]))
    filas = [["Pozo", "Bomba", "cap (bpd/rpm)", "RPM act.", "Torque medido", "BSW", "Qdil (bpd)", "IP cierre", "Qo disp.", "PIP cierre", "Fuente PIP", "Pwf ópt. empresa"]]
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        if an is None or an.pozo is None:
            continue
        p = an.pozo.par
        filas.append([pz, f"{p.marca or ''} {p.modelo or ''}", fmt(p.cap_bpd_rpm, 2), fmt(p.rpm_actual, 0), fmt(p.torque_medido, 0), fmt(p.bsw * 100, 1) + " %",
                      fmt(p.qdil, 0), fmt(p.ip_cierre, 2), fmt(getattr(p, "qo_disp_cierre", None), 0), fmt(getattr(p, "pip_cierre", None), 0),
                      getattr(p, "pip_cierre_fuente", "—"), fmt(p.pwf_optima_empresa, 0)])
    out.append(tabla(filas, [1.3 * cm, 2.6 * cm, 1.2 * cm, 1.1 * cm, 1.3 * cm, 1.1 * cm, 1.1 * cm, 1.1 * cm, 1.1 * cm, 1.2 * cm, 2.0 * cm, 1.4 * cm]))
    # 1.4 PVT
    out.append(Paragraph("1.4 PVT utilizado por pozo", ST["h2"]))
    filas = [["Pozo", "Nivel / origen", "°API", "γg", "Pb (psia)", "Rs_b (scf/STB)", "Bo_b", "Correlaciones elegidas", "Muestra de laboratorio"]]
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        per = an.perfil if an is not None else None
        if per is None:
            filas.append([pz, "sin PVT"] + [""] * 7)
            continue
        m = getattr(per, "muestra", None)
        filas.append([pz, {"NIVEL_1_POZO": "N1 propio", "NIVEL_2_ARENA": "N2 arena", "NIVEL_3_SINTETICO": "N3 sintético"}.get(per.origen, per.origen),
                      fmt(per.api, 1), fmt(per.sgg, 2), fmt(per.pb_psia, 0), fmt(per.rs_b, 0), fmt(per.bo_b, 4),
                      ", ".join(f"{k}: {v}" for k, v in (per.sel or {}).items()), getattr(m, "id_muestra", None) or "—"])
    out.append(tabla(filas, [1.3 * cm, 1.8 * cm, 1.0 * cm, 0.9 * cm, 1.4 * cm, 1.5 * cm, 1.2 * cm, 5.2 * cm, 2.6 * cm]))
    out.append(PageBreak())
    return out


def _parte2(sv, an_por_pozo: Dict[str, Any]) -> List[Any]:
    out: List[Any] = [Paragraph("Parte 2 · Cálculos", ST["h1"]), Paragraph("2.1 Ecuaciones empleadas", ST["h2"]),
                      Paragraph("Todas las ecuaciones del modelo, en el orden en que se usan. Las marcadas «sin verificar» provienen de una fuente "
                                "secundaria o del artículo que aún no se ha contrastado.", ST["p"])]
    for i, (titulo, eqs, nota) in enumerate(ECUACIONES, 1):
        bloque: List[Any] = [Paragraph(f"({i}) {titulo}", ST["h3"])]
        for e in eqs:
            try:
                bloque.append(ecuacion(e))
            except Exception:
                bloque.append(Paragraph(_esc(e), ST["peq"]))
        bloque.append(Paragraph(_esc(nota), ST["nota"]))
        out.append(KeepTogether(bloque))
    out.append(PageBreak())
    out.append(Paragraph("2.2 Resultados intermedios por pozo (con los datos empleados)", ST["h2"]))
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        out.append(Paragraph(pz, ST["h3"]))
        if an is None or an.estado != "OK" or an.pozo is None:
            out.append(Paragraph(f"No se pudo calcular: {_esc(getattr(an, 'error', None) or 'sin análisis')}", ST["p"]))
            continue
        s, p, ipr, fc = an.sim_actual or {}, an.pozo.par, an.pozo.ipr, an.fc
        filas = [["Magnitud", "Valor", "Cómo se obtuvo"],
                 ["Fc (eficiencia volumétrica)", fmt(fc.fc, 3), f"{fc.ruta} · modelo {fc.modelo} · n = {fc.n_datos}"],
                 ["Caudal de la bomba", f"{fmt(s.get('q_bomba_bpd'), 1)} bpd", f"Fc · cap ({fmt(p.cap_bpd_rpm, 2)}) · RPM ({fmt(s.get('rpm'), 0)})"],
                 ["Qo de petróleo", f"{fmt(s.get('qo_bnpd'), 1)} BNPD", f"(q bomba − qdil {fmt(p.qdil, 0)}) / (Bo {fmt(s.get('bo'), 3)} + WOR)"],
                 ["IPR", f"J = {fmt(ipr.j, 3)} bpd/psi", f"fuente {ipr.fuente} · Qo máx. {fmt(ipr.qmax, 0)} BNPD · P* {fmt(p.p_est, 0)} psi · Pb {fmt(ipr.pb, 0)} psi"],
                 ["Pwf · PIP", f"{fmt(s.get('pwf_psi'), 0)} · {fmt(s.get('pip_psi'), 0)} psi", "IPR inversa; PIP = Pwf − columna hasta la bomba"],
                 ["Presión de descarga", f"{fmt(s.get('p_descarga_psi'), 0)} psi", f"Pwh {fmt(p.pwh, 0)} + fricción {fmt(s.get('dp_friccion_psi'), 0)} + hidrostática {fmt(s.get('dp_hidrostatica_psi'), 0)}"],
                 ["Viscosidad media en el tubing", f"{fmt(s.get('mu_media_cp'), 0)} cP", f"Re máx. {fmt(s.get('re_max'), 2)} (laminar si < 2100)"],
                 ["ΔP de la bomba", f"{fmt(s.get('dp_bomba_psi'), 0)} psi", f"límite estator: {fmt(p.dp_max_bomba, 0) if p.dp_max_bomba else 'NO CARGADO'}"],
                 ["Torque", f"{fmt(s.get('torque_ftlb'), 0)} ft·lb", f"hidráulico {fmt(s.get('torque_hidraulico'), 0)} + viscoso {fmt(s.get('torque_viscoso'), 0)} (k = {fmt(an.pozo.k_torque, 2)}; medido {fmt(p.torque_medido, 0)})"]]
        out.append(tabla(filas, [4.2 * cm, 3.2 * cm, ANCHO_UTIL - 7.4 * cm]))
        if an.pozo.par.avisos:
            out.append(Paragraph("Avisos del cálculo: " + " · ".join(_esc(a) for a in an.pozo.par.avisos[:6]), ST["nota"]))
        out.append(Spacer(1, 0.2 * cm))
    out.append(PageBreak())
    return out


def _fig_ipr(an) -> Figure:
    fig = Figure(figsize=(6.4, 3.6))
    ax = fig.add_subplot(111)
    c, s, o = an.curva_ipr, an.sim_actual, an.opt
    ax.plot(c["qo_bnpd"], c["pwf_psi"], color=COL["oferta"], lw=2, label="IPR (oferta del yacimiento)")
    cu = o.curva if o is not None and o.curva is not None and len(o.curva) else None
    if cu is not None:
        ax.plot(cu["qo_bnpd"], cu["pwf_psi"], color=COL["optimo"], lw=1.5, label="Operación de la bomba (RPM variable)")
    ax.plot(s["qo_bnpd"], s["pwf_psi"], "o", color=COL["actual"], ms=9, label=f"Actual {s['rpm']:.0f} RPM")
    if an.sim_opt:
        ax.plot(an.sim_opt["qo_bnpd"], an.sim_opt["pwf_psi"], "*", color=COL["demanda"], ms=14, label=f"Óptimo {an.sim_opt['rpm']:.0f} RPM")
    ax.axhline(an.pozo.par.p_est, color="grey", ls=":", lw=1)
    ax.set_xlabel("Qo (BNPD)")
    ax.set_ylabel("Pwf (psi)")
    ax.set_title("IPR vs operación de la bomba", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    return fig


def _fig_limites(an) -> Optional[Figure]:
    o, par = an.opt, an.pozo.par
    cu = o.curva if o is not None else None
    if cu is None or not len(cu):
        return None
    fig = Figure(figsize=(6.4, 3.4))
    ax = fig.add_subplot(111)
    ax.plot(cu["rpm"], cu["dp_bomba_psi"], color="#6a1b9a", label="ΔP bomba (psi)")
    if par.dp_max_bomba:
        ax.axhline(par.dp_max_bomba, color="#6a1b9a", ls="--", lw=1, label="ΔP máx. estator")
    ax.set_xlabel("RPM")
    ax.set_ylabel("ΔP bomba (psi)", color="#6a1b9a")
    ax2 = ax.twinx()
    ax2.plot(cu["rpm"], cu["torque_ftlb"], color=COL["actual"], label="Torque (ft·lb)")
    tm = [x for x in (par.torque_max_cabilla, par.torque_max_bomba) if x]
    if tm:
        ax2.axhline(min(tm), color=COL["actual"], ls="--", lw=1, label="Torque máx.")
    ax2.set_ylabel("Torque (ft·lb)", color=COL["actual"])
    ax.axvline(par.rpm_actual, color="grey", ls=":", lw=1)
    ax.set_title("ΔP y torque contra RPM", fontsize=10)
    ax.grid(alpha=.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7)
    return fig


def _parte3(sv, an_por_pozo: Dict[str, Any], progreso) -> List[Any]:
    out: List[Any] = [Paragraph("Parte 3 · Gráficos", ST["h1"]),
                      Paragraph("Para cada pozo: (a) análisis nodal en la bomba, oferta del yacimiento contra demanda del sistema; (b) IPR contra la "
                                "operación de la bomba; (c) ΔP y torque contra RPM con sus límites.", ST["p"])]
    for i, pz in enumerate(sv.pozos(), 1):
        if progreso:
            progreso(i, len(sv.pozos()), f"Gráficos de {pz}")
        an = an_por_pozo.get(pz)
        out.append(Paragraph(pz, ST["h2"]))
        if an is None or an.estado != "OK" or an.pozo is None or an.sim_actual is None:
            out.append(Paragraph("Sin gráficos: el pozo no tiene análisis completo.", ST["p"]))
            continue
        try:
            df = curvas_nodales(an.pozo)
            fig = Figure(figsize=(7.2, 4.4))
            dibujar_nodal(fig, df, an.pozo.par, [("Actual", an.sim_actual, COL["actual"], "o")] + ([("Óptimo", an.sim_opt, COL["optimo"], "*")] if an.sim_opt else []),
                          titulo=f"{pz}: nodal en la bomba (oferta vs demanda)")
            out.append(_imagen(fig, ANCHO_UTIL * 0.92))
            out.append(Paragraph("Azul: presión que el yacimiento deja en la succión. Rojo: presión que la bomba debe vencer en la descarga. La distancia vertical "
                                 "entre ambas, en el Qo de operación, es el ΔP de la bomba. Verde: zona que el estator puede mover (si el ΔP máximo está cargado).", ST["nota"]))
        except Exception as e:
            out.append(Paragraph(f"No se pudo dibujar el nodal: {_esc(e)}", ST["p"]))
        try:
            out.append(_imagen(_fig_ipr(an), ANCHO_UTIL * 0.8))
            f2 = _fig_limites(an)
            if f2 is not None:
                out.append(_imagen(f2, ANCHO_UTIL * 0.8))
        except Exception as e:
            out.append(Paragraph(f"No se pudieron dibujar los gráficos de IPR/límites: {_esc(e)}", ST["p"]))
        out.append(PageBreak())
    return out


def _parte4(sv, an_por_pozo: Dict[str, Any]) -> List[Any]:
    out: List[Any] = [Paragraph("Parte 4 · Optimización del caudal máximo", ST["h1"]),
                      Paragraph("Se maximiza el Qo variando las RPM del variador dentro de los candados disponibles: PIP mínima, torque máximo, ΔP máximo del "
                                "estator y rango de frecuencia. «Limitante» es el candado que fija el tope. Un candado sin dato (límite no cargado) se marca "
                                "«no evaluado» y el resultado queda INCOMPLETO.", ST["p"])]
    filas = [["Pozo", "RPM act.", "RPM ópt.", "Hz ópt.", "Qo act.", "Qo ópt.", "ΔQo", "PIP ópt.", "Pwf ópt.", "Torque ópt.", "ΔP ópt.", "Limitante", "Estado"]]
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        o = an.opt if an is not None else None
        if o is None:
            filas.append([pz] + ["—"] * 12)
            continue
        filas.append([pz, fmt(o.rpm_actual, 0), fmt(o.rpm_optima, 0), fmt(o.hz_optima, 1), fmt(o.qo_actual, 0), fmt(o.qo_optimo, 0), fmt(o.delta_qo, 0),
                      fmt(o.pip_optima, 0), fmt(o.pwf_optima, 0), fmt(o.torque_optimo, 0), fmt(o.dp_optimo, 0), o.limitante or "—",
                      ("OK" if o.completo else "INCOMPLETO") if o.estado == "OPTIMO" else "SIN SOLUCIÓN"])
    out.append(tabla(filas, [1.3 * cm] + [1.15 * cm] * 10 + [1.8 * cm, 1.7 * cm]))
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        o = an.opt if an is not None else None
        if o is None:
            continue
        out.append(Paragraph(pz, ST["h2"]))
        cf = [["Candado", "Actual", "Óptimo", "Límite", "Nota"]]
        for cl in ("PIP", "TORQUE", "DELTA_P", "FRECUENCIA"):
            a = next((c for c in o.candados_actual if c.clave == cl), None)
            q = next((c for c in o.candados_optimo if c.clave == cl), None)
            def est(c):
                return "—" if c is None else ("no evaluado" if not c.evaluado else f"{'cumple' if c.ok else 'VIOLA'} ({fmt(c.valor, 0)})")
            ref = q or a
            cf.append([cl, est(a), est(q), f"{fmt(ref.limite, 0)} {ref.unidad}" if ref is not None and ref.evaluado else "no cargado", (ref.nota if ref is not None else "")])
        out.append(tabla(cf, [2.3 * cm, 3.2 * cm, 3.2 * cm, 2.6 * cm, ANCHO_UTIL - 11.3 * cm]))
        if an.barrido is not None and len(an.barrido):
            out.append(Paragraph("Escenarios: Qo óptimo para distintas PIP mínimas", ST["h3"]))
            fb = [["PIP mín. (psi)", "RPM ópt.", "Qo (BNPD)", "PIP (psi)", "Pwf (psi)", "Limitante"]]
            for _, r in an.barrido.iterrows():
                fb.append([fmt(r["pip_min_psi"], 0), fmt(r["rpm_optima"], 0), fmt(r["qo_bnpd"], 0), fmt(r["pip_psi"], 0), fmt(r["pwf_psi"], 0), r["limitante"] or "—"])
            out.append(tabla(fb, [2.4 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm, 3 * cm]))
        if o.mensajes:
            out.append(Paragraph("<br/>".join(_esc(m) for m in o.mensajes), ST["nota"]))
        out.append(Spacer(1, 0.2 * cm))
    out.append(PageBreak())
    return out


def _parte5(sv, sens: Dict[str, ResultadoSensibilidad]) -> List[Any]:
    out: List[Any] = [Paragraph("Parte 5 · Sensibilidades", ST["h1"]),
                      Paragraph("Se cambia cada variable que se puede modificar en campo (variador, características de la bomba, presión de cabezal, diluente) "
                                "y se mide el efecto sobre el Qo: (A) a las condiciones actuales y (B) en el Qo máximo seguro tras volver a optimizar las RPM. "
                                "No se incluyen variables del yacimiento ni del fluido que no se pueden cambiar sin intervención. Un efecto de 0 significa que la "
                                "variable no mueve el candado que hoy limita el Qo.", ST["p"])]
    if not sens:
        out.append(Paragraph("No se calcularon sensibilidades (no se solicitó o faltan datos).", ST["p"]))
        return out
    g = ranking_global(list(sens.values()))
    if len(g):
        out.append(Paragraph("5.1 Ranking global (promedio de todos los pozos)", ST["h2"]))
        filas = [["#", "Variable", "Grupo", "Efecto en Qo máx. (%)", "Efecto en Qo actual (%)", "Pozos"]]
        for _, r in g.iterrows():
            filas.append([int(r["rank"]), r["variable"], r["grupo"], fmt(r["efecto_max_pct"], 1), fmt(r["efecto_act_pct"], 1), int(r["pozos"])])
        out.append(tabla(filas, [0.8 * cm, 7.2 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm, 1.2 * cm]))
    out.append(Paragraph("5.2 Por pozo", ST["h2"]))
    for pz in sv.pozos():
        r = sens.get(pz)
        if r is None or r.tabla is None or r.tabla.empty:
            continue
        bloque: List[Any] = [Paragraph(f"{pz} — Qo actual {fmt(r.qo_act_base, 0)} · Qo máx. seguro {fmt(r.qo_max_base, 0)} BNPD (±{r.d * 100:.0f} %)", ST["h3"])]
        fig = Figure(figsize=(7.2, 3.6))
        dibujar_tornado(fig, r, "max")
        bloque.append(_imagen(fig, ANCHO_UTIL * 0.9))
        filas = [["#", "Variable", "Base", "−", "+", "Qo máx. (−)", "Qo máx. (+)", "Qo act. (−)", "Qo act. (+)", "Efecto %"]]
        for _, f in r.tabla.iterrows():
            filas.append([int(f["rank"]), f["variable"], fmt(f["base"], 2), fmt(f["valor_bajo"], 2), fmt(f["valor_alto"], 2), fmt(f["qo_max_bajo"], 1),
                          fmt(f["qo_max_alto"], 1), fmt(f["qo_act_bajo"], 1), fmt(f["qo_act_alto"], 1), fmt(f["efecto_max_pct"], 1)])
        bloque.append(tabla(filas, [0.6 * cm, 5.0 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.3 * cm]))
        if r.notas:
            bloque.append(Paragraph(" ".join(_esc(n) for n in r.notas), ST["nota"]))
        out.append(KeepTogether(bloque))
        out.append(Spacer(1, 0.3 * cm))
    out.append(PageBreak())
    return out


def _anexos(sv, an_por_pozo: Dict[str, Any]) -> List[Any]:
    out: List[Any] = [Paragraph("Anexos", ST["h1"]), Paragraph("A. Notas del analista por pozo (lo que falta, lo que se asumió y lo que conviene verificar)", ST["h2"])]
    for pz in sv.pozos():
        an = an_por_pozo.get(pz)
        if an is None or not an.comentarios:
            continue
        out.append(Paragraph(pz, ST["h3"]))
        filas = [["Tipo", "Módulo", "Nota"]] + [[c.nivel, c.modulo, c.texto] for c in an.comentarios[:25]]
        out.append(tabla(filas, [1.9 * cm, 1.8 * cm, ANCHO_UTIL - 3.7 * cm]))
    out.append(Paragraph("B. Parámetros de configuración usados", ST["h2"]))
    try:
        filas = [["Parámetro", "Valor", "Defecto", "Descripción"]]
        for it in sv.items_config():
            filas.append([it["clave"], str(it["valor"]), str(it["defecto"]), it["desc"]])
        out.append(tabla(filas, [3.8 * cm, 1.8 * cm, 1.8 * cm, ANCHO_UTIL - 7.4 * cm]))
    except Exception as e:
        out.append(Paragraph(f"No se pudo leer la configuración: {_esc(e)}", ST["p"]))
    out.append(Paragraph("C. Qué está verificado y qué no", ST["h2"]))
    out.append(Paragraph(
        "<b>Verificado contra la fuente original:</b> viscosidad de emulsión de Pal & Rhodes (Ec. 12), Pb/Rs/Bo de TOTAL, Bo de Vázquez-Beggs, "
        "viscosidad muerta de Beggs-Robinson y fórmula de Vogel con los datos del Cierre (reproduce «Qo max» y «Potencial»). "
        "<b>Sin verificar:</b> φ_100 de la emulsión (hay que medirlo en laboratorio), forma Bendakhlia-Aziz (artículo original), coeficientes de De Ghetto, "
        "fracción α de Shu, escalamiento del torque viscoso con las RPM, y la hipótesis de Fc constante frente a un modelo con deslizamiento. "
        "El IP impreso en la columna «IP» del Cierre no se pudo reproducir con la fórmula de Vogel (ver notas del analista).", ST["p"]))
    return out


# -------------------------------------------------------------------------------------
# función principal
# -------------------------------------------------------------------------------------
def generar_informe(sv, ruta: str | Path, sens: Optional[Dict[str, ResultadoSensibilidad]] = None,
                    progreso: Optional[Callable[[int, int, str], None]] = None,
                    cancelado: Optional[Callable[[], bool]] = None) -> Path:
    """
    Escribe el PDF en `ruta`. `sv` = Servicios (db, pozos(), obtener(pz), items_config()); los pozos sin análisis en caché salen como
    «sin analizar». `sens` = {pozo: ResultadoSensibilidad} (opcional). Devuelve la ruta escrita.
    """
    ruta = Path(ruta)
    an_por_pozo = {pz: sv.obtener(pz) for pz in sv.pozos()}
    fecha = datetime.now().strftime("%d/%m/%Y %H:%M")
    doc = SimpleDocTemplate(str(ruta), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.7 * cm,
                            title="Informe de análisis nodal y optimización BCP", author="PCP Nodal Optimizer")
    historia: List[Any] = []
    pasos = [("Portada y resumen", lambda: _portada(sv, an_por_pozo, fecha)), ("Parte 1: datos", lambda: _parte1(sv, an_por_pozo)),
             ("Parte 2: cálculos", lambda: _parte2(sv, an_por_pozo)), ("Parte 3: gráficos", lambda: _parte3(sv, an_por_pozo, None)),
             ("Parte 4: optimización", lambda: _parte4(sv, an_por_pozo)), ("Parte 5: sensibilidades", lambda: _parte5(sv, sens or {})),
             ("Anexos", lambda: _anexos(sv, an_por_pozo))]
    for i, (nombre, fn) in enumerate(pasos, 1):
        if cancelado and cancelado():
            raise RuntimeError("Generación del informe cancelada.")
        if progreso:
            progreso(i, len(pasos) + 1, nombre)
        historia += fn()
    if progreso:
        progreso(len(pasos) + 1, len(pasos) + 1, "Escribiendo el PDF…")
    doc.build(historia, onFirstPage=_pie, onLaterPages=_pie)
    return ruta
