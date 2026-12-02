# PCP Nodal Optimizer (VFD speed optimization for extra-heavy oil wells)

Desktop tool for **nodal analysis and VFD speed (RPM) optimization of Progressing Cavity Pump (PCP/BCP) wells**
in extra-heavy oil fields (Orinoco Belt type).

> **Public version.** All operator-, field- and laboratory-specific data (real PVT reports, well records,
> names, production history) has been removed. The repository ships only a **100 % synthetic demo dataset**.

## What it does
- **Data ingestion** (`ingesta_datos.py`, `base_datos.py`): cleans operator Excel reports and a manual Excel template into a SQLite database, with temporal cross-referencing of well tests and downhole-sensor data.
- **PVT engine** (`motor_pvt.py`): 3-tier fallback (own lab sample → inherited by sand → synthetic extra-heavy correlations), correlation ranking by average absolute error (EAP), and diluent blending (Lederer / Shu).
- **Nodal engine** (`motor_nodal.py`): IPR (Joshi / Bendakhlia-Aziz / Vogel), VLP with emulsion viscosity (Pal-Rhodes), rod/tubing friction, pump torque and ΔP.
- **Pump-factor calibration** (`calibracion_fc.py`) from well tests.
- **VFD optimizer** (`optimizador_vfd.py`): optimal RPM under PIP, torque, ΔP and rod-torque constraints.
- **GUI** (`app_gui.py`, CustomTkinter + Matplotlib), **PDF report** (`informe_pdf.py`), full **audit log** (`auditoria_log.py`) and **self-checks** (`verificar_calculos.py`).

## Quick start
```bash
pip install -r requirements.txt
python generar_datos_demo.py     # builds nodal_bcp.db with synthetic wells (already included)
python main.py                   # launches the GUI on the demo database
python verificar_calculos.py --db nodal_bcp.db   # arithmetic self-checks
```

## Demo data
`generar_datos_demo.py` creates 4 fictitious wells that exercise every PVT tier, plus:

| File | Purpose |
|---|---|
| `nodal_bcp.db` | ready-to-use demo database |
| `demo_data/Manual_Data_Template_BLANK.xlsx` | empty template: pump catalogue, well geometry, fluids, lab PVT |
| `demo_data/Manual_Data_Template_DEMO.xlsx` | same template filled with the synthetic values |
| `demo_data/well_tests_DEMO.csv`, `downhole_sensor_DEMO.csv` | synthetic well tests / sensor series |

To use your own data: fill the blank template (row 1 = field names, row 2 = format/units, row 3 = example, data from row 4) and import it from the *Ingestion & Database* tab, or run `python ingesta_datos.py your_file.xlsx`.

## Notes
- The code, UI and comments are in Spanish (original working language); the documentation is in English.
- Demo values are invented and **not representative of any real field**. Do not use results for operational decisions.
- Correlations are taken from the open literature (De Ghetto et al., Vázquez-Beggs, Beggs-Robinson, Kartoatmodjo-Schmidt, Egbogah-Ng, Lederer-Shu, Pal-Rhodes, Joshi, Vogel).

## License
MIT (add your name in `LICENSE` before publishing).
