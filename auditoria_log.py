# -*- coding: utf-8 -*-
"""
auditoria_log.py
================
Bitácora técnica (auditoría) del Optimizador Nodal BCP - extra-heavy oil field

Objetivo
--------
Cada decisión automática del programa (ruta PVT elegida, correlación seleccionada por
menor EAP, bomba asignada a una prueba, Fc calibrado, restricción violada, dato
descartado por sospechoso, etc.) queda registrada con fecha/hora, módulo, pozo y un
texto en lenguaje técnico. Así el ingeniero puede justificar ante supervisión/gerencia
POR QUÉ el software llegó a cada resultado (trazabilidad).

Uso
---
    from auditoria_log import obtener_bitacora
    log = obtener_bitacora()
    log.decision("motor_pvt", "Se eligió De Ghetto para Pb (EAP 8.2 %)", id_pozo="DEMO-05")
    log.exportar_txt("bitacora.txt")

La bitácora vive en memoria (para mostrarla en vivo en la GUI mediante `suscribir`) y,
si se le adjunta la base de datos (`adjuntar_db`), también se persiste en SQLite.
Este módulo NO importa a base_datos.py (evita importaciones circulares): la base de
datos se pasa como objeto con un método `insertar_bitacora(dict)`.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Orden de severidad (para filtrar por nivel mínimo)
NIVELES = ("INFO", "DECISION", "AVISO", "ALERTA", "ERROR")
_ORDEN_NIVEL = {n: i for i, n in enumerate(NIVELES)}


@dataclass
class EntradaBitacora:
    """Una línea de la bitácora técnica."""
    fecha_hora: str
    modulo: str
    nivel: str
    id_pozo: Optional[str]
    mensaje: str
    detalle: Optional[Dict[str, Any]] = None

    def a_linea(self) -> str:
        pozo = f"[{self.id_pozo}] " if self.id_pozo else ""
        return f"{self.fecha_hora}  {self.nivel:<8} {self.modulo:<18} {pozo}{self.mensaje}"


class Bitacora:
    """Bitácora técnica thread-safe con persistencia opcional y suscriptores (GUI)."""

    def __init__(self, db: Any = None, max_memoria: int = 5000) -> None:
        self._db = db
        self._max = max_memoria
        self._entradas: List[EntradaBitacora] = []
        self._suscriptores: List[Callable[[EntradaBitacora], None]] = []
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ config
    def adjuntar_db(self, db: Any) -> None:
        """Adjunta la base de datos (objeto con `insertar_bitacora(dict)`)."""
        self._db = db

    def suscribir(self, callback: Callable[[EntradaBitacora], None]) -> None:
        """Registra una función que se llama con cada nueva entrada (p. ej. la GUI)."""
        with self._lock:
            self._suscriptores.append(callback)

    # ---------------------------------------------------------------- registro
    def registrar(self, modulo: str, mensaje: str, nivel: str = "INFO",
                  id_pozo: Optional[str] = None,
                  detalle: Optional[Dict[str, Any]] = None) -> EntradaBitacora:
        nivel = nivel.upper()
        if nivel not in _ORDEN_NIVEL:
            nivel = "INFO"
        e = EntradaBitacora(
            fecha_hora=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            modulo=modulo, nivel=nivel, id_pozo=id_pozo,
            mensaje=str(mensaje), detalle=detalle)
        with self._lock:
            self._entradas.append(e)
            if len(self._entradas) > self._max:
                del self._entradas[: len(self._entradas) - self._max]
            suscriptores = list(self._suscriptores)
            db = self._db
        # Persistencia y notificación NUNCA deben tumbar el cálculo
        if db is not None:
            try:
                db.insertar_bitacora({
                    "fecha_hora": e.fecha_hora, "modulo": e.modulo, "nivel": e.nivel,
                    "id_pozo": e.id_pozo, "mensaje": e.mensaje,
                    "detalle": json.dumps(e.detalle, default=str, ensure_ascii=False)
                    if e.detalle else None})
            except Exception:
                pass
        for cb in suscriptores:
            try:
                cb(e)
            except Exception:
                pass
        return e

    # Atajos por nivel
    def info(self, modulo, mensaje, id_pozo=None, detalle=None):
        return self.registrar(modulo, mensaje, "INFO", id_pozo, detalle)

    def decision(self, modulo, mensaje, id_pozo=None, detalle=None):
        return self.registrar(modulo, mensaje, "DECISION", id_pozo, detalle)

    def aviso(self, modulo, mensaje, id_pozo=None, detalle=None):
        return self.registrar(modulo, mensaje, "AVISO", id_pozo, detalle)

    def alerta(self, modulo, mensaje, id_pozo=None, detalle=None):
        return self.registrar(modulo, mensaje, "ALERTA", id_pozo, detalle)

    def error(self, modulo, mensaje, id_pozo=None, detalle=None):
        return self.registrar(modulo, mensaje, "ERROR", id_pozo, detalle)

    # ---------------------------------------------------------------- consulta
    def entradas(self, id_pozo: Optional[str] = None, modulo: Optional[str] = None,
                 nivel_min: str = "INFO") -> List[EntradaBitacora]:
        minimo = _ORDEN_NIVEL.get(nivel_min.upper(), 0)
        with self._lock:
            return [e for e in self._entradas
                    if (id_pozo is None or e.id_pozo == id_pozo)
                    and (modulo is None or e.modulo == modulo)
                    and _ORDEN_NIVEL[e.nivel] >= minimo]

    def a_texto(self, id_pozo: Optional[str] = None, modulo: Optional[str] = None,
                nivel_min: str = "INFO") -> str:
        return "\n".join(e.a_linea() for e in self.entradas(id_pozo, modulo, nivel_min))

    def exportar_txt(self, ruta: str | Path, id_pozo: Optional[str] = None,
                     modulo: Optional[str] = None, nivel_min: str = "INFO") -> Path:
        """Exporta la bitácora a un .txt (UTF-8) listo para anexar al informe."""
        ruta = Path(ruta)
        encabezado = (
            "BITÁCORA TÉCNICA - OPTIMIZADOR NODAL BCP (extra-heavy oil field)\n"
            f"Generada: {datetime.now():%Y-%m-%d %H:%M:%S}\n" + "=" * 100 + "\n")
        ruta.write_text(encabezado + self.a_texto(id_pozo, modulo, nivel_min) + "\n",
                        encoding="utf-8")
        return ruta

    def limpiar_memoria(self) -> None:
        with self._lock:
            self._entradas.clear()

    def como_dicts(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [asdict(e) for e in self._entradas]


# --- Instancia global (singleton) compartida por todos los módulos ----------------
_BITACORA_GLOBAL: Optional[Bitacora] = None
_LOCK_GLOBAL = threading.Lock()


def obtener_bitacora() -> Bitacora:
    """Devuelve la bitácora única de la aplicación (se crea en el primer uso)."""
    global _BITACORA_GLOBAL
    with _LOCK_GLOBAL:
        if _BITACORA_GLOBAL is None:
            _BITACORA_GLOBAL = Bitacora()
        return _BITACORA_GLOBAL
