"""Figuras del dashboard. Estilo: sin marcos, cuadrícula tenue, gris para el
contexto y un color de énfasis para el hallazgo; títulos declarativos."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRIS, GRIS_CLARO = "#8A9099", "#D5D8DD"
AZUL, ROJO, VERDE, AMBAR = "#1F4E79", "#C0392B", "#2A9D8F", "#E9A23B"
COLOR_SEG = {"Vecinos de la tienda": VERDE, "Rutas lejanas": ROJO,
             "Pedidos de reunión": AMBAR}
COLOR_TURNO = {"Comida": GRIS, "Cena": ROJO}

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRIS_CLARO, "axes.grid": True, "grid.color": "#ECEEF1",
    "grid.linewidth": .8, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 110,
})


def _seg_color(nombre, i=0):
    return COLOR_SEG.get(nombre, [AZUL, GRIS, "#7B5EA7", "#B5651D"][i % 4])


def fig_tendencia(df, meta):
    """Tiempo medio semanal por turno vs. meta."""
    d = df.copy()
    d["semana"] = d["fecha"].dt.to_period("W").dt.start_time
    t = d.pivot_table(index="semana", columns="turno", values="tiempo_entrega_min", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for tur in t.columns:
        ax.plot(t.index, t[tur], marker="o", lw=3 if tur == "Cena" else 1.8,
                color=COLOR_TURNO.get(tur, AZUL))
        ax.annotate(tur, (t.index[-1], t[tur].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center",
                    color=COLOR_TURNO.get(tur, AZUL), fontweight="bold")
    ax.axhline(meta, color="black", ls="--", lw=1)
    ax.text(t.index[0], meta - 1.3, f"Meta {meta} min", fontsize=9)
    ax.set_ylabel("Tiempo medio (min)")
    if {"Cena", "Comida"} <= set(t.columns):
        n = int((t["Cena"] > t["Comida"]).sum())
        ax.set_title(f"La cena tarda más que la comida en {n} de {len(t)} semanas")
    else:
        ax.set_title("Tiempo medio semanal de entrega")
    ax.margins(x=.12)
    fig.autofmt_xdate(rotation=0, ha="center")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d-%b"))
    fig.tight_layout()
    return fig


def fig_hist_box(df, col, etiqueta, lo, hi):
    """Histograma + diagrama de caja con límites de Tukey."""
    s = df[col].dropna()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 3.8), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    a1.hist(s, bins=30, color=GRIS_CLARO, edgecolor="white")
    fuera = s[(s < lo) | (s > hi)]
    a1.hist(fuera, bins=30, range=(s.min(), s.max()), color=ROJO)
    a1.axvline(s.mean(), color=AZUL, lw=2)
    a1.axvline(s.median(), color=VERDE, lw=2, ls="--")
    a1.text(.98, .93, f"Media {s.mean():.1f}  |  Mediana {s.median():.1f}",
            transform=a1.transAxes, ha="right", va="top", fontsize=9)
    a1.set_ylabel("Pedidos")
    a1.set_title(f"{etiqueta}: {len(fuera)} valores atípicos (rojo) según Tukey")
    a2.boxplot(s, vert=False, widths=.6, patch_artist=True,
               boxprops=dict(facecolor=GRIS_CLARO, color=GRIS),
               medianprops=dict(color=VERDE, lw=2),
               flierprops=dict(marker="o", markerfacecolor=ROJO, markeredgecolor=ROJO, ms=4))
    a2.set_yticks([]); a2.grid(False)
    a2.set_xlabel(etiqueta)
    fig.tight_layout()
    return fig


def fig_subgrupos(df, meta):
    """Distribución del tiempo por turno y lluvia."""
    grupos = [("Comida", "No"), ("Comida", "Sí"), ("Cena", "No"), ("Cena", "Sí")]
    datos = [df.loc[(df.turno == t) & (df.lluvia == l), "tiempo_entrega_min"] for t, l in grupos]
    etiq = [f"{t}\n{'con lluvia' if l == 'Sí' else 'sin lluvia'}" for t, l in grupos]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bp = ax.boxplot(datos, tick_labels=etiq, patch_artist=True, widths=.6,
                    medianprops=dict(color="black", lw=2),
                    flierprops=dict(marker="o", ms=3, markerfacecolor=GRIS, markeredgecolor=GRIS))
    for caja, (t, l) in zip(bp["boxes"], grupos):
        caja.set_facecolor(ROJO if (t, l) == ("Cena", "Sí") else GRIS_CLARO)
        caja.set_edgecolor(GRIS)
    ax.axhline(meta, color="black", ls="--", lw=1)
    ax.set_ylabel("Tiempo de entrega (min)")
    ax.set_title("Cena con lluvia es el escenario más lento")
    fig.tight_layout()
    return fig


def fig_antes_despues(df_raw, df_clean):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    for ax, col, ttl in zip(axes, ["tiempo_entrega_min", "monto_pedido_mxn"],
                            ["Tiempo (min)", "Monto (MXN)"]):
        ax.boxplot([df_raw[col].dropna(), df_clean[col]], tick_labels=["Antes", "Después"],
                   patch_artist=True, widths=.55, medianprops=dict(color="black", lw=2),
                   boxprops=dict(facecolor=GRIS_CLARO, color=GRIS),
                   flierprops=dict(marker="o", ms=3, markerfacecolor=ROJO, markeredgecolor=ROJO))
        ax.set_title(ttl)
    fig.suptitle("Capping: se recortan los extremos y se conservan todas las filas",
                 x=.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    return fig


def fig_t(res):
    """Medias con IC 95 % por grupo y diferencia."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.1), gridspec_kw={"width_ratios": [1.3, 1]})
    for i, (nom, m, ic, col) in enumerate([(res["b"], res["media_b"], res["ic_b"], GRIS),
                                           (res["a"], res["media_a"], res["ic_a"], ROJO)]):
        a1.errorbar(i, m, yerr=[[m - ic[0]], [ic[1] - m]], fmt="o", color=col, ms=9, capsize=6, lw=2)
        a1.text(i, ic[1] + .5, f"{m:.1f}", ha="center", fontweight="bold", color=col)
    a1.set_xticks([0, 1], [res["b"], res["a"]]); a1.set_xlim(-.6, 1.6)
    a1.set_ylabel("Tiempo medio (min) e IC 95 %")
    a1.set_title("Las medias no se traslapan")
    lo, hi = res["ic"]
    a2.errorbar(res["dif"], 0, xerr=[[res["dif"] - lo], [hi - res["dif"]]], fmt="D",
                color=ROJO, ms=9, capsize=6, lw=2)
    a2.axvline(0, color="black", lw=1)
    a2.set_yticks([]); a2.grid(axis="y", visible=False)
    a2.text(res["dif"], .12, f"{res['dif']:.1f} min\n[{lo:.1f}; {hi:.1f}]", ha="center", fontsize=9)
    a2.set_ylim(-.5, .5); a2.set_xlim(-1, max(hi + 2, 10))
    a2.set_xlabel("Diferencia Cena – Comida (min)")
    a2.set_title("IC 95 % no incluye el 0")
    fig.tight_layout()
    return fig


def fig_regresion(df, res, x="distancia_km", y="tiempo_entrega_min"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.3), gridspec_kw={"width_ratios": [1.5, 1]})
    a1.scatter(df[x], df[y], s=14, color=GRIS, alpha=.6)
    xs = np.linspace(df[x].min(), df[x].max(), 50)
    a1.plot(xs, res["intercepto"] + res["pendiente"] * xs, color=ROJO, lw=3)
    a1.set_xlabel("Distancia (km)"); a1.set_ylabel("Tiempo (min)")
    a1.set_title(f"Cada km suma ≈ {res['pendiente']:.1f} min (r = {res['r']:.2f})")
    a2.scatter(res["ajustados"], res["residuos"], s=12, color=GRIS, alpha=.6)
    a2.axhline(0, color=ROJO, lw=1.5)
    a2.set_xlabel("Valores ajustados"); a2.set_ylabel("Residuo")
    a2.set_title("Diagnóstico de residuos")
    fig.tight_layout()
    return fig


def fig_silueta(sc, k):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ks = list(sc)
    ax.plot(ks, list(sc.values()), color=GRIS, lw=1.8, marker="o")
    ax.plot([k], [sc[k]], marker="o", ms=12, color=ROJO)
    ax.annotate(f"k = {k}\nsilueta {sc[k]:.3f}", (k, sc[k]), xytext=(10, -26),
                textcoords="offset points", color=ROJO, fontweight="bold")
    ax.set_xticks(ks); ax.set_xlabel("Número de segmentos (k)")
    ax.set_ylabel("Coeficiente de silueta")
    mejor = max(sc, key=sc.get)
    ax.set_title(f"La silueta es máxima con k = {mejor}")
    fig.tight_layout()
    return fig


def fig_segmentos(d, cent):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (nom, g) in enumerate(d.groupby("segmento")):
        ax.scatter(g["distancia_km"], g["monto_pedido_mxn"], s=22, alpha=.65,
                   color=_seg_color(nom, i), label=f"{nom} ({len(g)})")
    for i, fila in cent.iterrows():
        ax.scatter(fila["distancia_km"], fila["monto_pedido_mxn"], marker="X", s=190,
                   color="black", edgecolor="white", zorder=5)
    ax.scatter([], [], marker="X", s=90, color="black", label="Centroide")
    ax.set_xlabel("Distancia (km)"); ax.set_ylabel("Monto del pedido (MXN)")
    ax.set_title("Tres tipos de entrega con necesidades distintas")
    ax.legend(frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(.5, -.18), ncol=4)
    fig.tight_layout()
    return fig


def fig_perfil_segmentos(perfil, meta):
    """Tiempo medio y % tarde por segmento."""
    p = perfil.sort_values("tiempo_entrega_min")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 2.9))
    cols = [_seg_color(s, i) for i, s in enumerate(p["segmento"])]
    a1.barh(p["segmento"], p["tiempo_entrega_min"], color=cols)
    a1.axvline(meta, color="black", ls="--", lw=1)
    for y, v in enumerate(p["tiempo_entrega_min"]):
        a1.text(v + .5, y, f"{v:.0f}", va="center", fontweight="bold")
    a1.set_title("Tiempo medio (min)"); a1.grid(axis="y", visible=False)
    a2.barh(p["segmento"], p["pct_tarde"], color=cols)
    for y, v in enumerate(p["pct_tarde"]):
        a2.text(v + 1, y, f"{v:.0f} %", va="center", fontweight="bold")
    a2.set_title(f"% de entregas fuera de meta"); a2.set_yticks([])
    a2.grid(axis="y", visible=False); a2.set_xlim(0, 118)
    fig.tight_layout()
    return fig


def fig_colonias(t):
    """% de entregas fuera de meta por colonia (agregado; sin datos individuales)."""
    t = t.sort_values("pct_tarde")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    cols = [ROJO if v == t["pct_tarde"].max() else GRIS_CLARO for v in t["pct_tarde"]]
    ax.barh(t.index, t["pct_tarde"], color=cols)
    for y, (v, n) in enumerate(zip(t["pct_tarde"], t["pedidos"])):
        ax.text(v + 1, y, f"{v:.0f} %  ({n} pedidos)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(t["pct_tarde"].max() * 1.45, 10)); ax.grid(axis="y", visible=False)
    ax.set_xlabel("% de entregas fuera de meta")
    ax.set_title(f"{t['pct_tarde'].idxmax()} es la colonia con más entregas tardías")
    fig.tight_layout()
    return fig
