"""Lógica analítica del proyecto (Unidades 1-5). El dashboard solo la consume.

Situación: reparto a domicilio de una pizzería de barrio.
Pregunta de decisión: ¿qué cambiar para que más entregas lleguen en <= 40 min?
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RUTA_DATOS = Path(__file__).parent / "datos" / "entregas_pizzeria.csv"
RUTA_CLIENTES = Path(__file__).parent / "datos" / "clientes.csv"
META_MIN = 40                      # meta del negocio: entregar en <= 40 min
VARS_NUM = ["distancia_km", "monto_pedido_mxn", "tiempo_entrega_min"]
VARS_KM = ["distancia_km", "monto_pedido_mxn", "tiempo_entrega_min"]


def cargar_datos(ruta=RUTA_DATOS):
    return pd.read_csv(ruta, parse_dates=["fecha"])


def cargar_clientes(ruta=RUTA_CLIENTES):
    """Datos de contacto completos (simulados). NO mostrar tal cual: usar privacidad.py."""
    return pd.read_csv(ruta, dtype=str)


def resumen_clientes(df_clean, meta=META_MIN):
    """Métricas por cliente (sin datos personales; la llave es cliente_id)."""
    d = df_clean.assign(tarde=df_clean["tiempo_entrega_min"] > meta)
    g = d.groupby("cliente_id").agg(
        Pedidos=("pedido_id", "count"),
        Gasto_total_MXN=("monto_pedido_mxn", "sum"),
        Tiempo_medio_min=("tiempo_entrega_min", "mean"),
        Pct_fuera_de_meta=("tarde", "mean"),
        Ultimo_pedido=("fecha", "max"),
    ).reset_index()
    g["Pct_fuera_de_meta"] *= 100
    return g


# ───────────────────────── U2: descriptiva y Tukey ─────────────────────────
def limites_tukey(s):
    s = s.dropna()
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def descriptiva(df, cols=VARS_NUM):
    filas = []
    for c in cols:
        s = df[c].dropna()
        lo, hi = limites_tukey(s)
        filas.append({
            "variable": c, "n": len(s), "faltantes": int(df[c].isna().sum()),
            "media": s.mean(), "mediana": s.median(), "desv_est": s.std(),
            "mínimo": s.min(), "máximo": s.max(), "rango": s.max() - s.min(),
            "Q1": s.quantile(.25), "Q3": s.quantile(.75),
            "límite_inf_Tukey": lo, "límite_sup_Tukey": hi,
            "atípicos": int(((s < lo) | (s > hi)).sum()),
        })
    return pd.DataFrame(filas).set_index("variable")


def marcar_atipicos(df, col="tiempo_entrega_min"):
    lo, hi = limites_tukey(df[col])
    return (df[col] < lo) | (df[col] > hi)


# ───────────────────────── U3: preparación y limpieza ──────────────────────
def limpiar(df):
    """Regla de dominio -> imputación por mediana -> capping -> z-score y min-max."""
    d = df.copy()
    # 0) Regla de dominio: ninguna entrega real tarda < 5 min (error de captura)
    d["tiempo_invalido"] = d["tiempo_entrega_min"] < 5
    d.loc[d["tiempo_invalido"], "tiempo_entrega_min"] = np.nan
    # 1) Imputación por mediana (distribuciones asimétricas: la media se distorsiona)
    for c in ["distancia_km", "monto_pedido_mxn", "tiempo_entrega_min"]:
        d[c + "_imputado"] = d[c].isna()
        d[c] = d[c].fillna(d[c].median())
    # 2) Capping (winsorización); no se elimina ninguna fila
    #    tiempo: límites de Tukey (los atípicos son incidentes, no clientes típicos)
    lo, hi = limites_tukey(d["tiempo_entrega_min"])
    d["tiempo_entrega_min_recortado"] = (d["tiempo_entrega_min"] < lo) | (d["tiempo_entrega_min"] > hi)
    d["tiempo_entrega_min"] = d["tiempo_entrega_min"].clip(lo, hi)
    #    monto: percentil 99 (Tukey marcaría ~16 % de pedidos grandes legítimos)
    p99 = d["monto_pedido_mxn"].quantile(.99)
    d["monto_pedido_mxn_recortado"] = d["monto_pedido_mxn"] > p99
    d["monto_pedido_mxn"] = d["monto_pedido_mxn"].clip(upper=p99)
    # 3) Estandarización z-score (para K-means) y min-max (índices 0-1 para leer)
    z = StandardScaler().fit_transform(d[VARS_KM])
    for i, c in enumerate(VARS_KM):
        d["z_" + c] = z[:, i]
    for c in VARS_NUM:
        d["mm_" + c] = (d[c] - d[c].min()) / (d[c].max() - d[c].min())
    d["tarde"] = d["tiempo_entrega_min"] > META_MIN
    return d


def resumen_limpieza(df_raw, df_clean):
    return {
        "imputados_distancia": int(df_raw["distancia_km"].isna().sum()),
        "imputados_monto": int(df_raw["monto_pedido_mxn"].isna().sum()),
        "invalidos_tiempo": int(df_clean["tiempo_invalido"].sum()),
        "recortados_tiempo": int(df_clean["tiempo_entrega_min_recortado"].sum()),
        "recortados_monto": int(df_clean["monto_pedido_mxn_recortado"].sum()),
    }


def antes_despues(df_raw, df_clean):
    """Cómo cambian los resultados al limpiar (requisito 3, nivel Completo)."""
    def metricas(d):
        x = d.dropna(subset=["distancia_km"])
        r = stats.pearsonr(x["distancia_km"], x["tiempo_entrega_min"])[0]
        a = d.loc[d.turno == "Cena", "tiempo_entrega_min"]
        b = d.loc[d.turno == "Comida", "tiempo_entrega_min"]
        t = stats.ttest_ind(a, b)
        return {
            "Tiempo medio (min)": d["tiempo_entrega_min"].mean(),
            "Desv. est. del tiempo (min)": d["tiempo_entrega_min"].std(),
            "Monto medio (MXN)": d["monto_pedido_mxn"].mean(),
            "Desv. est. del monto (MXN)": d["monto_pedido_mxn"].std(),
            "Pearson r (distancia–tiempo)": r,
            "Dif. medias Cena–Comida (min)": a.mean() - b.mean(),
            "Estadístico t": t.statistic,
        }
    tab = pd.DataFrame({"Antes": metricas(df_raw), "Después": metricas(df_clean)})
    tab["Cambio"] = tab["Después"] - tab["Antes"]
    return tab


# ───────────────────────── U4: inferencia ──────────────────────────────────
def prueba_t(df, col="tiempo_entrega_min", grupo="turno", a="Cena", b="Comida"):
    """t de Student (varianzas iguales) + IC 95 % de la diferencia + supuestos."""
    x, y = df.loc[df[grupo] == a, col], df.loc[df[grupo] == b, col]
    nx, ny = len(x), len(y)
    t, p = stats.ttest_ind(x, y, equal_var=True)
    gl = nx + ny - 2
    sp = np.sqrt(((nx - 1) * x.var() + (ny - 1) * y.var()) / gl)
    ee = sp * np.sqrt(1 / nx + 1 / ny)
    dif = x.mean() - y.mean()
    tc = stats.t.ppf(.975, gl)
    lev = stats.levene(x, y)
    welch = stats.ttest_ind(x, y, equal_var=False)
    return {
        "a": a, "b": b, "n_a": nx, "n_b": ny, "media_a": x.mean(), "media_b": y.mean(),
        "dif": dif, "t": t, "gl": gl, "p": p,
        "ic": (dif - tc * ee, dif + tc * ee), "d_cohen": dif / sp,
        "levene_p": lev.pvalue, "welch_p": welch.pvalue,
        "sesgo_a": stats.skew(x), "sesgo_b": stats.skew(y),
        "ic_a": stats.t.interval(.95, nx - 1, x.mean(), x.sem()),
        "ic_b": stats.t.interval(.95, ny - 1, y.mean(), y.sem()),
    }


def regresion(df, x="distancia_km", y="tiempo_entrega_min"):
    r = stats.linregress(df[x], df[y])
    n = len(df)
    tc = stats.t.ppf(.975, n - 2)
    pred = r.intercept + r.slope * df[x]
    res = df[y] - pred
    mitad = pred > pred.median()
    return {
        "n": n, "pendiente": r.slope, "intercepto": r.intercept, "r": r.rvalue,
        "r2": r.rvalue ** 2, "p": r.pvalue,
        "ic_pendiente": (r.slope - tc * r.stderr, r.slope + tc * r.stderr),
        "residuos": res, "ajustados": pred,
        "shapiro_p": stats.shapiro(res.sample(min(n, 500), random_state=1)).pvalue,
        "levene_res_p": stats.levene(res[mitad], res[~mitad]).pvalue,
        "spearman": stats.spearmanr(df[x], df[y])[0],
    }


# ───────────────────────── U5: K-means y silueta ───────────────────────────
def seleccionar_k(Xz, rango=range(2, 7)):
    sc = {}
    for k in rango:
        et = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(Xz)
        sc[k] = silhouette_score(Xz, et)
    return sc, max(sc, key=sc.get)


ACCIONES = {
    "Vecinos de la tienda": "Entrega en bici/moto ligera, pedido mínimo con envío gratis y combos pequeños para subir el ticket.",
    "Zona media habitual": "Mantener el servicio actual; reforzar con repartidor extra en cena y avisar el tiempo estimado por WhatsApp.",
    "Rutas lejanas": "Envío escalonado por kilómetro, moto dedicada en cena y promesa de tiempo de 45 min en lugar de 30.",
    "Pedidos de reunión": "Pedidos programados con anticipación, cajas térmicas y descuento por preorden para repartir la carga fuera del pico.",
}


def nombrar(perfil, monto_ref):
    """Nombra cada clúster con base en los promedios reales (no en su etiqueta)."""
    nombres = {}
    resto = []
    for c, fila in perfil.iterrows():
        if fila["monto_pedido_mxn"] > 1.6 * monto_ref:
            nombres[c] = "Pedidos de reunión"
        else:
            resto.append(c)
    resto = sorted(resto, key=lambda c: perfil.loc[c, "distancia_km"])
    for i, c in enumerate(resto):
        if i == 0:
            nombres[c] = "Vecinos de la tienda"
        elif i == len(resto) - 1:
            nombres[c] = "Rutas lejanas"
        else:
            nombres[c] = "Zona media habitual" + ("" if len(resto) <= 3 else f" {i}")
    return nombres


def segmentar(df_clean, k=None):
    # Se vuelve a estandarizar con los datos recibidos (p. ej. ya filtrados)
    escalador = StandardScaler().fit(df_clean[VARS_KM])
    Xz = escalador.transform(df_clean[VARS_KM])
    sc, k_opt = seleccionar_k(Xz)
    k = k or k_opt
    km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(Xz)
    d = df_clean.copy()
    d["cluster"] = km.labels_
    perfil = d.groupby("cluster").agg(
        entregas=("pedido_id", "count"), distancia_km=("distancia_km", "mean"),
        monto_pedido_mxn=("monto_pedido_mxn", "mean"),
        tiempo_entrega_min=("tiempo_entrega_min", "mean"),
        pct_tarde=("tarde", "mean"),
        pct_cena=("turno", lambda s: (s == "Cena").mean()),
    )
    perfil["pct_tarde"] *= 100
    perfil["pct_cena"] *= 100
    nombres = nombrar(perfil, df_clean["monto_pedido_mxn"].median())
    perfil["segmento"] = perfil.index.map(nombres)
    perfil["acción"] = perfil["segmento"].map(
        lambda s: ACCIONES.get(s, ACCIONES["Zona media habitual"]))
    d["segmento"] = d["cluster"].map(nombres)
    # Centroides en unidades reales (inverse_transform manual)
    cent = pd.DataFrame(escalador.inverse_transform(km.cluster_centers_), columns=VARS_KM)
    cent["segmento"] = cent.index.map(nombres)
    return {"df": d, "k": k, "k_opt": k_opt, "silueta": sc, "perfil": perfil,
            "centroides": cent, "silueta_final": sc.get(k, np.nan)}
