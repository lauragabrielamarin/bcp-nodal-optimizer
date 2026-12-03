# -*- coding: utf-8 -*-
"""
generar_datos_demo.py
=====================
Builds a 100 % SYNTHETIC demo dataset so anyone can try the PCP Nodal Optimizer without real field data.

Everything here is fictitious (invented wells, pumps, PVT and production tests). It is NOT real data from
any operator, field or laboratory.

Usage
-----
    python generar_datos_demo.py            # creates nodal_bcp.db + demo_data/*.xlsx|csv
    python main.py                          # open the app on the demo database

Outputs
-------
    nodal_bcp.db                              SQLite database ready to use (git-ignored)
    demo_data/demo_nodal_bcp.db               copy of the demo database (versioned)
    demo_data/Manual_Data_Template_DEMO.xlsx  template filled with the synthetic values (re-importable)
    demo_data/Manual_Data_Template_BLANK.xlsx empty template to type your own data
    demo_data/*.csv                           the synthetic tests / downhole-sensor series, for reference

Demo wells (all synthetic):
    DEMO-01  Sand A  has its own lab PVT sample          -> PVT level 1 (own sample)
    DEMO-02  Sand A  no sample, inherits from DEMO-01     -> PVT level 2 (inherited by sand)
    DEMO-03  Sand B  no sample for the sand              -> PVT level 3 (synthetic correlations)
    DEMO-04  Sand B  idem
"""
from __future__ import annotations

import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path(__file__).resolve().parent
sys.path.insert(0, str(CARPETA))

from base_datos import BaseDatos  # noqa: E402
from ingesta_datos import exportar_plantilla_manual  # noqa: E402

RNG = np.random.default_rng(42)
PRES_VIVO = (3000, 2700, 2400, 2100, 1800, 1500, 1200, 900, 750)
TEMP_VIVO = (130, 150, 170, 200, 250)


# ----------------------------------------------------------------------------- synthetic PVT
def _visc_muerto(t_f: float, mu_ref: float) -> float:
    """Smooth dead-oil viscosity decay with temperature (fictitious)."""
    return mu_ref * float(np.exp(-0.052 * (t_f - 130.0)))


def muestra_sintetica(idm: str, arena: str, api: float, rs: float, pb: float, tyac: float, mu130: float) -> dict:
    cab = dict(id_muestra=idm, pozo_origen=idm, arena=arena, macolla="DM-1", api60=api, rs_flash_pcn_bn=rs,
               pb_psia=pb, tyac_f=tyac, bo_pb=1.03, rho_pb_gcc=0.99, sgg=None,
               informe="SYNTHETIC-DEMO", fecha_muestra="2024-01-01")
    filas = []
    for t in (tyac, 130, 150, 170, 200):
        filas.append(dict(tipo="MUERTO", temp_f=float(t), visc_cp=round(_visc_muerto(t, mu130), 1)))
    for t in TEMP_VIVO:
        for p in PRES_VIVO:
            mu = _visc_muerto(t, mu130) * (0.62 + 0.38 * (p / 3000.0)) * 0.9
            filas.append(dict(tipo="VIVO", temp_f=float(t), presion_psi=float(p), visc_cp=round(mu, 1)))
    for p in (2000, 1500, 1000, pb):                                     # compressibility above Pb
        filas.append(dict(tipo="ECC", temp_f=float(tyac), presion_psi=float(p),
                          vol_rel=round(1.0 - 9e-6 * (p - pb), 4), densidad_gcc=round(0.99 + 1.2e-5 * (p - pb), 4),
                          co_1_psi=5.0e-6))
    for p in (0.8 * pb, 0.5 * pb, 0.3 * pb):                             # below Pb
        filas.append(dict(tipo="ECC", temp_f=float(tyac), presion_psi=round(p, 0),
                          vol_rel=round(1.0 + 1.1 * (pb - p) / pb * 0.25, 4), funcion_y=round(4.5 + p / pb, 3)))
    return {"cab": cab, "puntos": pd.DataFrame(filas)}


# ----------------------------------------------------------------------------- main builder
def construir(ruta_db: Path) -> BaseDatos:
    if ruta_db.exists():
        ruta_db.unlink()
    db = BaseDatos(ruta_db)

    # Pump catalogue (fictitious manufacturers)
    for marca, modelo, desp, dpmax, tq in (("DEMOPUMP", "D-30-1500", 3.0, 2200.0, 650.0),
                                           ("DEMOPUMP", "D-45-1800", 4.5, 2600.0, 900.0)):
        ok, err = db.guardar_manual("catalogo_bomba", dict(
            marca=marca, modelo=modelo, desplazamiento_bpd_rpm=desp, delta_p_max_psi=dpmax,
            torque_max_bomba_ftlb=tq, rpm_min=50, rpm_max=400, eficiencia_nueva_frac=0.85,
            notas="Synthetic demo pump"), origen="DEMO")
        if err:
            print("catalogo:", err)

    pozos = [  # id, sand, Tyac, Pest, kh, kv, TVD arena, MD arena, TVD pump, MD pump, API, pump model, rpm0
        ("DEMO-01", "Sand A", 115, 520, 3500, 1200, 1650, 4900, 1371, 1480, 8.0, ("DEMOPUMP", "D-30-1500", 3.0), 160),
        ("DEMO-02", "Sand A", 115, 540, 3200, 1100, 1700, 5000, 1400, 1520, 8.2, ("DEMOPUMP", "D-30-1500", 3.0), 180),
        ("DEMO-03", "Sand B", 110, 480, 4000, 1500, 1600, 4700, 1350, 1450, 7.9, ("DEMOPUMP", "D-45-1800", 4.5), 140),
        ("DEMO-04", "Sand B", 110, 500, 2800, 900, 1620, 4800, 1360, 1470, 8.1, ("DEMOPUMP", "D-45-1800", 4.5), 150),
    ]
    hoy = date(2025, 1, 31)
    pruebas, sensor, bombas = [], [], []
    for k, (pz, arena, tyac, pest, kh, kv, tvda, mda, tvdb, mdb, api, (marca, modelo, cap), rpm0) in enumerate(pozos):
        db.asegurar_pozo(pz, codigo_oficial=f"OFC-{9000 + k:04d}", arena=arena, macolla="DM-1")
        ok, err = db.guardar_manual("geometria_pozo", dict(
            id_pozo=pz, tyac_f=tyac, tcabezal_f=95, presion_estatica_psi=pest, longitud_horizontal_ft=3000,
            espesor_neto_ft=45, kh_md=kh, kv_md=kv, tvd_arena_ft=tvda, md_arena_ft=mda, tvd_bomba_ft=tvdb,
            md_bomba_ft=mdb, diametro_interno_tubing_in=2.992, diametro_cabilla_in=1.0, grado_cabilla="D",
            torque_max_cabilla_ftlb=1800), origen="DEMO")
        ok2, err2 = db.guardar_manual("fluidos_pozo", dict(
            id_pozo=pz, api_crudo=api, sgg=0.64, sgw=1.01, salinidad_ppm=15000, api_diluente=50,
            caudal_diluente_bpd=120), origen="DEMO")
        if err or err2:
            print(pz, err, err2)

        bombas.append(dict(id_bomba=f"{pz}-B1", id_pozo=pz, marca=marca, modelo=modelo, cap_bcp_bpd_rpm=cap,
                           fecha_activacion="2024-06-01", fecha_retiro=None, estado="ACTUAL", fuente="DEMO"))
        for i in range(6):                                                     # well tests
            f = hoy - timedelta(days=int(25 - i * 4))
            rpm = rpm0 + RNG.normal(0, 4)
            eff = 0.62 + RNG.normal(0, 0.02)
            qb = cap * rpm * eff
            bsw = 12 + RNG.normal(0, 1.5)
            qdil = 120.0
            qo = max(qb * (1 - bsw / 100) - qdil, 0)
            pruebas.append(dict(
                id_prueba=f"{pz}-T{i+1}", id_pozo=pz, fecha=f.isoformat(), fuente="TANQUE", es_estimada=0,
                nro_prueba=i + 1, duracion_h=24, rpm=round(rpm, 1), torque_lbft=round(650 + rpm * 1.4, 0),
                amp=round(30 + rpm * 0.05, 1), qt_bpd=round(qb, 1), qb_bpd=round(qb, 1), qo_bnpd=round(qo, 1),
                qdil_bdnpd=qdil, qw_bapd=round(qb * bsw / 100, 1), qg_mpcn=round(qo * 60 / 1000, 2),
                rgp_pcn_bn=60, bsw_pct=round(bsw, 1), api_mezcla=round(api + 3.8, 1), p_cabezal_psi=100,
                temp_f=108, pip_psi=round(330 + RNG.normal(0, 15), 0), efic_bcp_frac=round(eff, 3),
                validacion="SI", bomba_cap_bpd_rpm=cap, bomba_estado="ACTUAL", valida_para_fc_actual=1))
        for d in range(30):                                                    # downhole sensor, daily
            f = hoy - timedelta(days=29 - d)
            sensor.append(dict(id_pozo=pz, fecha=f.isoformat(), pip_psi=round(330 + RNG.normal(0, 12), 1),
                               pd_psi=round(1500 + RNG.normal(0, 25), 1), temp_f=round(112 + RNG.normal(0, 0.8), 1),
                               rpm=round(rpm0 + RNG.normal(0, 3), 1), amp=round(30 + rpm0 * 0.05 + RNG.normal(0, 0.4), 1)))

    df_b, df_p, df_s = pd.DataFrame(bombas), pd.DataFrame(pruebas), pd.DataFrame(sensor)
    rep = []                                                                   # current-state report
    for (pz, arena, tyac, pest, *_r) in pozos:
        pb = df_b[df_b.id_pozo == pz].iloc[0]
        ult = df_p[df_p.id_pozo == pz].iloc[-1]
        rep.append(dict(id_pozo=pz, fecha_reporte=hoy.isoformat(), p_yac_psi=pest, marca=pb.marca, modelo=pb.modelo,
                        cap_bcp_bpd_rpm=pb.cap_bcp_bpd_rpm, fecha_activacion=pb.fecha_activacion,
                        rpm_actual=ult.rpm, rpm_operacion=ult.rpm, torque_lbft=ult.torque_lbft, amp=ult.amp,
                        estatus="ACTIVO", pip_sensor_psi=ult.pip_psi, p_cabezal_psi=100, bsw_pct=ult.bsw_pct,
                        prof_bb_tvd_ft=[g[8] for g in pozos if g[0] == pz][0]))
    db.reemplazar_filas("reporte_estado", pd.DataFrame(rep))
    db.reemplazar_filas("bombas_instaladas", df_b)
    db.reemplazar_filas("pruebas_pozo", df_p)
    db.reemplazar_filas("sensor_fondo", df_s)

    # One lab sample for Sand A only (tiers 1/2 and 3 can all be exercised)
    m = muestra_sintetica("DEMO-01", "Sand A", api=8.0, rs=45.0, pb=450.0, tyac=115.0, mu130=9000.0)
    db.guardar_pvt_lab(m["cab"], m["puntos"], silencioso=True)

    out = CARPETA / "demo_data"
    out.mkdir(exist_ok=True)
    df_p.to_csv(out / "well_tests_DEMO.csv", index=False)
    df_s.to_csv(out / "downhole_sensor_DEMO.csv", index=False)
    shutil.copy(ruta_db, out / "demo_nodal_bcp.db")                          # tracked copy; the root DB is git-ignored
    exportar_plantilla_manual(out / "Manual_Data_Template_DEMO.xlsx", db)
    exportar_plantilla_manual(out / "Manual_Data_Template_BLANK.xlsx", None)
    return db


if __name__ == "__main__":
    destino = CARPETA / "nodal_bcp.db"
    construir(destino)
    print(f"Demo database created: {destino}")
    print("Run:  python main.py")
