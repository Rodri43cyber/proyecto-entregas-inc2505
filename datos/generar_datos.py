"""Genera el dataset simulado del proyecto (semilla fija = reproducible).

Situación: pizzería de barrio con reparto a domicilio. Se simulan 8 semanas de
entregas (28-sep-2026 a 22-nov-2026). Los problemas de calidad (GPS que falla,
errores de captura, entregas extraordinariamente tardías) se diseñaron a propósito.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(2505)   # 2505 = clave de la materia INC-2505
N = 480

# --- Fechas (más pedidos de jueves a domingo) -------------------------------
dias = pd.date_range("2026-09-28", "2026-11-22", freq="D")
peso_dia = np.array([1.0 if d.dayofweek < 3 else 1.8 for d in dias])
fecha = rng.choice(dias, size=N, p=peso_dia / peso_dia.sum())

turno = rng.choice(["Comida", "Cena"], size=N, p=[0.40, 0.60])
lluvia = rng.choice(["No", "Sí"], size=N, p=[0.75, 0.25])
repartidor = np.where(
    turno == "Comida",
    rng.choice(["R1", "R2", "R3"], size=N),
    rng.choice(["R4", "R5"], size=N),          # en cena solo hay 2 repartidores
)

# --- Tipos de pedido latentes (no se guardan en el CSV) ----------------------
g = rng.choice(4, size=N, p=[0.40, 0.30, 0.15, 0.15])
dist = np.select(
    [g == 0, g == 1, g == 2, g == 3],
    [rng.uniform(0.4, 2.4, N), rng.uniform(2.5, 4.8, N),
     rng.uniform(5.0, 8.5, N), rng.uniform(0.8, 6.0, N)])
monto = np.select(
    [g == 0, g == 1, g == 2, g == 3],
    [rng.normal(260, 60, N), rng.normal(380, 80, N),
     rng.normal(420, 90, N), rng.normal(1150, 220, N)])
monto = np.clip(monto, 120, None).round(0)
n_pizzas = np.maximum(1, np.round(monto / 190 + rng.normal(0, 0.4, N))).astype(int)

# --- Tiempo de entrega (min) --------------------------------------------------
cena = (turno == "Cena").astype(int)
llu = (lluvia == "Sí").astype(int)
tiempo = 11 + 5.0 * dist + 0.6 * n_pizzas + 7 * cena + 5 * llu + rng.normal(0, 3.5, N)

df = pd.DataFrame({
    "pedido_id": [f"P{i:04d}" for i in range(1, N + 1)],
    "fecha": pd.to_datetime(fecha),
    "turno": turno, "lluvia": lluvia, "repartidor": repartidor,
    "n_pizzas": n_pizzas,
    "distancia_km": dist.round(2),
    "monto_pedido_mxn": monto,
    "tiempo_entrega_min": tiempo.round(1),
}).sort_values("fecha").reset_index(drop=True)
df["pedido_id"] = [f"P{i:04d}" for i in range(1, N + 1)]

# --- Problemas de calidad diseñados ------------------------------------------
# 1) Entregas anormalmente tardías (pedido olvidado, moto averiada, accidente vial).
#    El 60 % ocurre en noches de lluvia: patrón propio del problema.
cand_llu = df.index[(df.turno == "Cena") & (df.lluvia == "Sí")].to_numpy()
cand_otr = df.index.difference(cand_llu).to_numpy()
idx_tarde = np.concatenate([rng.choice(cand_llu, 9, replace=False),
                            rng.choice(cand_otr, 6, replace=False)])
df.loc[idx_tarde, "tiempo_entrega_min"] += rng.uniform(35, 80, len(idx_tarde)).round(1)
# 2) Errores de captura: el repartidor cerró el pedido al salir (1-4 min).
idx_cierre = rng.choice(df.index.difference(idx_tarde), 3, replace=False)
df.loc[idx_cierre, "tiempo_entrega_min"] = rng.uniform(1, 4, 3).round(1)
# 3) Typos de monto (cero de más).
idx_typo = rng.choice(df.index, 2, replace=False)
df.loc[idx_typo, "monto_pedido_mxn"] *= 10
# 4) GPS fallido -> distancia faltante (7 %) y monto no capturado (4 %).
df.loc[rng.choice(df.index, int(.07 * N), replace=False), "distancia_km"] = np.nan
df.loc[rng.choice(df.index, int(.04 * N), replace=False), "monto_pedido_mxn"] = np.nan

salida = Path(__file__).parent / "entregas_pizzeria.csv"
df.to_csv(salida, index=False)
print(f"{len(df)} registros -> {salida}")
print(df.isna().sum())
