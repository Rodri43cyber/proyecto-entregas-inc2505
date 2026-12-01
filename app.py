"""Dashboard Streamlit · INC-2505 · Aristides Caballero Alfaro
Reparto a domicilio de una pizzería de barrio: ¿cómo lograr que más entregas
lleguen en el tiempo prometido?   Ejecutar:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import analisis as A
import graficas as G
import privacidad as P

st.set_page_config(page_title="Entregas a tiempo · Pizzería de barrio",
                   page_icon="🍕", layout="wide")


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ───────────────────────── Datos (se cachean) ─────────────────────────────
@st.cache_data
def preparar():
    raw = A.cargar_datos()
    return raw, A.limpiar(raw)


raw_all, clean_all = preparar()


@st.cache_data
def cargar_clientes():
    return A.cargar_clientes()


clientes_all = cargar_clientes()   # datos de contacto: nunca se muestran sin enmascarar

# ───────────────────────── Filtros interactivos ───────────────────────────
st.sidebar.header("Filtros")
turnos = st.sidebar.multiselect("Turno", ["Comida", "Cena"], default=["Comida", "Cena"])
lluvias = st.sidebar.multiselect("Lluvia", ["No", "Sí"], default=["No", "Sí"])
f_min, f_max = raw_all["fecha"].min().date(), raw_all["fecha"].max().date()
rango = st.sidebar.date_input("Periodo", value=(f_min, f_max), min_value=f_min, max_value=f_max)
if isinstance(rango, (tuple, list)) and len(rango) == 2:
    ini, fin = rango
else:
    ini, fin = f_min, f_max
meta = st.sidebar.slider("Meta de entrega (min)", 25, 60, A.META_MIN, step=5,
                         help="Tiempo máximo que la pizzería promete al cliente.")
k_sel = st.sidebar.selectbox("Número de segmentos (k)",
                             ["Automático (silueta)", 2, 3, 4, 5, 6])
st.sidebar.caption("Los filtros afectan a todas las pestañas. La limpieza de datos "
                   "se calcula siempre con el conjunto completo.")


def filtrar(d):
    m = (d["turno"].isin(turnos) & d["lluvia"].isin(lluvias)
         & (d["fecha"].dt.date >= ini) & (d["fecha"].dt.date <= fin))
    return d[m].copy()


raw, clean = filtrar(raw_all), filtrar(clean_all)
clean["tarde"] = clean["tiempo_entrega_min"] > meta

if len(clean) < 40 or clean["turno"].nunique() < 2:
    st.warning("Con estos filtros quedan muy pocos pedidos, o solo un turno, y "
               "no se pueden calcular las pruebas estadísticas. Amplía los filtros.")
    st.stop()

# ───────────────────────── Cálculos ───────────────────────────────────────
pct_ok = 100 * (1 - clean["tarde"].mean())
t_res = A.prueba_t(clean)
r_res = A.regresion(clean)
seg = A.segmentar(clean, None if k_sel == "Automático (silueta)" else int(k_sel))
perfil, d_seg = seg["perfil"], seg["df"]
ck = clean[(clean.turno == "Cena") & (clean.lluvia == "Sí")]
pct_ok_cena = 100 * (1 - clean.loc[clean.turno == "Cena", "tarde"].mean())
pct_ok_comida = 100 * (1 - clean.loc[clean.turno == "Comida", "tarde"].mean())

# ───────────────────────── Encabezado ─────────────────────────────────────
st.title("🍕 La cena pierde ≈ "
         f"{t_res['dif']:.0f} minutos frente a la comida: ahí está la oportunidad")
st.caption(f"Reparto a domicilio · {len(clean)} entregas analizadas · "
           f"{ini:%d-%b-%Y} a {fin:%d-%b-%Y} · Datos simulados · "
           "INC-2505 · Aristides Caballero Alfaro")

tabs = st.tabs(["📌 Resumen ejecutivo", "1 · Situación y datos", "2 · Exploración",
                "3 · Limpieza", "4 · Inferencia", "5 · Segmentos", "👥 Clientes",
                "✅ Recomendación"])

# ═════════════════════ RESUMEN EJECUTIVO ═════════════════════════════════
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Entregas dentro de {meta} min", f"{pct_ok:.0f} %",
              help="Porcentaje de pedidos entregados dentro de la meta.")
    c2.metric("Tiempo medio", f"{clean['tiempo_entrega_min'].mean():.1f} min",
              f"{clean['tiempo_entrega_min'].mean() - meta:+.1f} vs meta", delta_color="inverse")
    c3.metric("Cena vs. comida", f"+{t_res['dif']:.1f} min",
              f"IC 95 %: {t_res['ic'][0]:.1f} a {t_res['ic'][1]:.1f}", delta_color="off")
    c4.metric("Cumplimiento en cena con lluvia",
              f"{100 * (1 - ck['tarde'].mean()):.0f} %" if len(ck) else "—",
              f"{100 * (1 - ck['tarde'].mean()) - pct_ok:+.0f} pts vs total" if len(ck) else None,
              delta_color="normal")
    st.divider()
    a, b = st.columns(2)
    with a:
        st.subheader("Hallazgo 1 · El turno de cena es más lento")
        mostrar(G.fig_tendencia(clean, meta))
    with b:
        st.subheader("Hallazgo 2 · La lluvia agrava el problema")
        mostrar(G.fig_subgrupos(clean, meta))
    st.divider()
    st.subheader("Hallazgo 3 · Tres tipos de entrega, tres acciones distintas")
    mostrar(G.fig_perfil_segmentos(perfil, meta))
    st.success(
        f"**Recomendación:** reforzar el turno de cena con un repartidor adicional como piloto "
        f"de 4 semanas, y tratar cada tipo de entrega con su propia regla "
        f"(ver pestaña *Recomendación*). Hoy solo {pct_ok_cena:.0f} % de las cenas llega "
        f"en {meta} min frente a {pct_ok_comida:.0f} % de las comidas.")

# ═════════════════════ 1 · SITUACIÓN Y DATOS ═════════════════════════════
with tabs[1]:
    st.header("Situación y pregunta de decisión")
    st.markdown(
        "Una pizzería de barrio promete entregar en un tiempo máximo, pero el dueño "
        "percibe quejas sobre todo por la noche. **Pregunta de decisión:** "
        "*¿qué cambio operativo (personal, zonas, promesa de tiempo) logra que más "
        "pedidos lleguen dentro de la meta, y dónde conviene aplicarlo?*")
    st.subheader("Descripción del dataset")
    st.markdown(
        "**Fuente:** registro simulado de 480 entregas de 8 semanas (28-sep a 22-nov-2026), "
        "generado con semilla fija (`datos/generar_datos.py`) para que sea reproducible. "
        "Replica el formato de un sistema de pedidos de una sucursal; los clientes (nombre, teléfono, "
        "correo, domicilio) son inventados y se muestran siempre protegidos (pestaña *Clientes*).")
    st.dataframe(pd.DataFrame({
        "Variable": ["pedido_id", "cliente_id", "fecha", "turno", "lluvia", "repartidor", "n_pizzas",
                     "distancia_km", "monto_pedido_mxn", "tiempo_entrega_min"],
        "Tipo de dato": ["Identificador (texto)", "Identificador (seudónimo)", "Fecha (temporal)", "Categórica nominal",
                         "Categórica binaria", "Categórica nominal (seudónimo)",
                         "Numérica discreta", "Numérica continua (razón)",
                         "Numérica continua (razón)", "Numérica continua (razón)"],
        "Descripción": ["Folio del pedido", "Cliente que hizo el pedido (se muestra como seudónimo)", "Día del pedido", "Comida o Cena",
                        "¿Llovía durante la entrega?", "Código del repartidor (R1–R5)",
                        "Pizzas en el pedido", "Distancia tienda–domicilio (GPS)",
                        "Importe del pedido en pesos", "Minutos desde la salida hasta la entrega"],
    }), hide_index=True)
    st.subheader("Consideración ética y de privacidad")
    st.markdown(
        "**Riesgo identificado:** un registro de entregas real permitiría reconstruir hábitos "
        "y domicilios de clientes, y evaluar de forma punitiva a repartidores concretos.")
    st.markdown(
        "**Protocolo de manejo ético:**\n"
        "1. *Minimización:* del domicilio solo se usa la colonia y la distancia en km; calle y número no se muestran.\n"
        "2. *Seudonimización:* los repartidores aparecen como R1–R5 y el tablero **no** los compara entre sí.\n"
        "3. *Granularidad reducida:* se registra el día y el turno, no la hora exacta ni la ubicación.\n"
        "4. *Enmascaramiento y agregación:* nombre, teléfono y correo se muestran parcialmente ocultos; "
        "las conclusiones se reportan por grupos (colonia, turno, segmento) y nunca con menos de "
        f"{P.K_MINIMO} clientes.\n"
        "5. *Uso acotado:* los datos sirven para mejorar el servicio, no para sancionar personas.\n"
        "6. *Transparencia:* se declara que los datos son simulados; con datos reales se requeriría aviso de privacidad.")
    st.subheader("¿Por qué este dataset sirve para la pregunta?")
    st.markdown(
        "- Mide directamente el resultado a mejorar (`tiempo_entrega_min`).\n"
        "- Incluye los factores sobre los que el dueño puede decidir o que condicionan el servicio: "
        "turno, lluvia, distancia y tamaño del pedido.\n"
        "- Tiene volumen suficiente (n = 480) para comparar grupos y detectar segmentos.\n"
        "- Sus problemas de calidad (GPS fallido, errores de captura, incidentes) son los que "
        "aparecen en un negocio real y obligan a preparar los datos.")

# ═════════════════════ 2 · EXPLORACIÓN ═══════════════════════════════════
with tabs[2]:
    st.header("Estadística descriptiva y exploratoria")
    var = st.selectbox("Variable a explorar",
                       ["tiempo_entrega_min", "distancia_km", "monto_pedido_mxn"],
                       format_func=lambda v: {"tiempo_entrega_min": "Tiempo de entrega (min)",
                                              "distancia_km": "Distancia (km)",
                                              "monto_pedido_mxn": "Monto del pedido (MXN)"}[v])
    etiqueta = {"tiempo_entrega_min": "Tiempo de entrega (min)", "distancia_km": "Distancia (km)",
                "monto_pedido_mxn": "Monto del pedido (MXN)"}[var]
    desc = A.descriptiva(raw)
    lo, hi = desc.loc[var, "límite_inf_Tukey"], desc.loc[var, "límite_sup_Tukey"]
    izq, der = st.columns([3, 2])
    with izq:
        mostrar(G.fig_hist_box(raw, var, etiqueta, lo, hi))
    with der:
        f = desc.loc[var]
        st.markdown("**Medidas (datos originales, sin limpiar)**")
        st.dataframe(pd.DataFrame({"Valor": [f["media"], f["mediana"], f["desv_est"],
                                              f["mínimo"], f["máximo"], f["rango"],
                                              lo, hi, f["atípicos"]]},
                                  index=["Media", "Mediana", "Desv. estándar", "Mínimo", "Máximo",
                                         "Rango", "Límite inferior (Tukey)", "Límite superior (Tukey)",
                                         "Atípicos (regla IQR)"]).round(2))
        st.caption("Regla de Tukey: atípico si < Q1 − 1.5·IQR o > Q3 + 1.5·IQR.")
    s_ = raw[var].dropna()
    sesgo = "mayor" if s_.mean() > s_.median() else "menor"
    st.info(
        f"**Lectura:** la media ({s_.mean():.1f}) es {sesgo} que la mediana ({s_.median():.1f}) y la "
        f"desviación estándar es {s_.std():.1f}. Los extremos tiran de la media; por eso "
        "para describir un pedido típico conviene la mediana.")
    st.subheader("Anomalías propias del problema (tiempo de entrega)")
    at = raw[A.marcar_atipicos(raw)]
    if len(at):
        en_lluvia = ((at.turno == "Cena") & (at.lluvia == "Sí")).mean() * 100
        base = ((raw.turno == "Cena") & (raw.lluvia == "Sí")).mean() * 100
        st.markdown(
            f"- Se detectan **{len(at)} entregas atípicas** de {len(raw)}. La mayoría son "
            f"incidentes (pedido olvidado, moto averiada, accidente vial), no clientes lejanos.\n"
            f"- **{en_lluvia:.0f} %** ocurren en *cena con lluvia*, escenario que representa solo "
            f"**{base:.0f} %** de los pedidos: la lluvia nocturna concentra los incidentes.\n"
            "- Los valores muy bajos (1–4 min) son errores de captura: el repartidor cerró el "
            "pedido al salir, no al entregar.")
        st.dataframe(at[["pedido_id", "fecha", "turno", "lluvia", "distancia_km",
                         "tiempo_entrega_min"]].sort_values("tiempo_entrega_min", ascending=False),
                     hide_index=True)
    st.subheader("Comparación entre subgrupos")
    g = clean.groupby(["turno", "lluvia"])["tiempo_entrega_min"].agg(
        Pedidos="count", Mediana="median", Media="mean", Desv="std").round(1)
    st.dataframe(g)
    st.markdown(
        "**Conclusión accionable:** turno y lluvia pesan parecido (≈ 6 min cada uno), y se suman: "
        "la cena con lluvia es el peor escenario. La lluvia no se controla, el personal de la cena sí; "
        "por eso la primera intervención es reforzar la **cena**, con un plan especial para días de lluvia.")

# ═════════════════════ 3 · LIMPIEZA ══════════════════════════════════════
with tabs[3]:
    st.header("Preparación y limpieza de datos")
    rl = A.resumen_limpieza(raw_all, clean_all)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Distancias imputadas", rl["imputados_distancia"])
    k2.metric("Montos imputados", rl["imputados_monto"])
    k3.metric("Tiempos inválidos (< 5 min)", rl["invalidos_tiempo"])
    k4.metric("Valores recortados (capping)", rl["recortados_tiempo"] + rl["recortados_monto"])
    st.subheader("Qué técnica se usó y por qué")
    st.markdown(
        "| Técnica | Dónde se aplicó | Por qué esta y no otra |\n|---|---|---|\n"
        "| **Imputación por mediana** | `distancia_km`, `monto_pedido_mxn` y los 3 tiempos inválidos | "
        "Las variables son asimétricas: la media la distorsionan los pedidos grandes; la mediana no. "
        "Borrar filas habría quitado ≈ 10 % de los datos. |\n"
        "| **Capping (winsorización)** | `tiempo_entrega_min` en los límites de Tukey; `monto_pedido_mxn` en el percentil 99 | "
        "Los incidentes inflaban la varianza, pero son entregas reales que no se quieren perder. "
        "En el monto no se usó Tukey porque marcaría ≈ 17 % de pedidos grandes legítimos; el "
        "percentil 99 solo toca los errores de captura. |\n"
        "| **Estandarización z-score** | Las 3 variables de K-means | "
        "K-means usa distancias; sin escalar, el monto (cientos de pesos) dominaría a la distancia (km). "
        "Se prefiere z-score a min-max porque no queda atado a un extremo. |\n"
        "| **Escalado min-max (0–1)** | Índices comparables de cada variable | "
        "Sirve para leer perfiles en una escala común; se usa solo para visualizar, no para modelar. |")
    st.subheader("Cómo cambia el resultado con la limpieza")
    mostrar(G.fig_antes_despues(raw_all, clean_all))
    ad = A.antes_despues(raw_all, clean_all).round(3)
    st.dataframe(ad)
    st.info(
        "**Lectura:** la desviación estándar del tiempo baja y la correlación distancia–tiempo "
        f"sube de {ad.loc['Pearson r (distancia–tiempo)', 'Antes']:.2f} a "
        f"{ad.loc['Pearson r (distancia–tiempo)', 'Después']:.2f}: los incidentes escondían la relación real. "
        "La conclusión sobre la cena no cambia, solo se vuelve más nítida (t aumenta).")

# ═════════════════════ 4 · INFERENCIA ════════════════════════════════════
with tabs[4]:
    st.header("Análisis inferencial")
    st.subheader("A. ¿La cena tarda más que la comida? (t de Student)")
    st.markdown(
        "- **H₀:** el tiempo medio de entrega en cena es igual al de comida (μ_cena = μ_comida).\n"
        "- **H₁:** son distintos (μ_cena ≠ μ_comida). Nivel de significancia α = 0.05.")
    mostrar(G.fig_t(t_res))
    m1, m2, m3 = st.columns(3)
    m1.metric("Diferencia de medias", f"{t_res['dif']:.2f} min")
    m2.metric("t (gl = " + str(t_res["gl"]) + ")", f"{t_res['t']:.2f}")
    m3.metric("Valor p", fmt_p(t_res["p"]))
    st.markdown(
        f"**Interpretación:** como p {fmt_p(t_res['p'])} < 0.05 se rechaza H₀. Con 95 % de confianza, "
        f"la cena tarda entre **{t_res['ic'][0]:.1f} y {t_res['ic'][1]:.1f} min más**. "
        f"El tamaño del efecto (d de Cohen = {t_res['d_cohen']:.2f}) es moderado.")
    st.markdown(
        f"**Supuestos:** *Varianzas iguales* — Levene p = {t_res['levene_p']:.2f} (se cumple, por eso "
        f"Student); la versión de Welch da la misma conclusión (p {fmt_p(t_res['welch_p'])}). "
        f"*Normalidad* — hay ligera asimetría (sesgo {t_res['sesgo_a']:.2f} y {t_res['sesgo_b']:.2f}), "
        "pero con n > 190 por grupo el teorema central del límite la hace tolerable. "
        "*Independencia* — se asume entre pedidos, aunque pedidos del mismo repartidor y de la misma "
        "noche pueden estar relacionados.")
    st.divider()
    st.subheader("B. ¿Cuánto añade cada kilómetro? (regresión lineal simple)")
    st.markdown("- **Variable explicativa:** distancia (km) · **Respuesta:** tiempo de entrega (min).\n"
                "- **H₀:** pendiente = 0 (la distancia no se asocia con el tiempo).")
    mostrar(G.fig_regresion(clean, r_res))
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Pearson r", f"{r_res['r']:.2f}")
    q2.metric("R²", f"{r_res['r2']:.2f}")
    q3.metric("Pendiente", f"{r_res['pendiente']:.2f} min/km")
    q4.metric("Valor p", fmt_p(r_res["p"]))
    st.markdown(
        f"**Interpretación:** relación positiva y fuerte (r = {r_res['r']:.2f}). Cada km adicional se asocia con "
        f"**{r_res['pendiente']:.1f} min más** (IC 95 %: {r_res['ic_pendiente'][0]:.1f} a "
        f"{r_res['ic_pendiente'][1]:.1f}); la distancia explica ≈ {100 * r_res['r2']:.0f} % de la variación del tiempo. "
        f"Con 0 km el modelo predice ≈ {r_res['intercepto']:.0f} min (preparación y salida).")
    st.warning(
        f"**Limitaciones y supuestos.** Linealidad: la nube sigue una recta. Homocedasticidad: Levene sobre "
        f"residuos p = {r_res['levene_res_p']:.2f} (aceptable). Normalidad de residuos: Shapiro p "
        f"{fmt_p(r_res['shapiro_p'])} → **no se cumple del todo** (cola derecha por incidentes); Spearman "
        f"ρ = {r_res['spearman']:.2f} confirma la asociación sin suponer normalidad. "
        "**Correlación no implica causalidad:** la distancia se asocia con el tiempo, pero también "
        "influyen turno, lluvia o tráfico que este modelo simple no incluye; y turno está mezclado "
        "con el repartidor (en cena solo trabajan R4 y R5), así que no se puede separar su efecto con estos datos.")

# ═════════════════════ 5 · SEGMENTOS ═════════════════════════════════════
with tabs[5]:
    st.header("Segmentación de entregas con K-means")
    st.markdown("Variables: distancia, monto y tiempo, estandarizadas (z-score). "
                "Se probó k = 2 a 6 y se eligió con el coeficiente de silueta.")
    izq, der = st.columns([2, 3])
    with izq:
        mostrar(G.fig_silueta(seg["silueta"], seg["k"]))
    with der:
        mejor = seg["k_opt"]
        st.markdown(
            f"**Por qué k = {seg['k']}:** la silueta es máxima en k = {mejor} "
            f"({seg['silueta'][mejor]:.3f}). Con k = {seg['k']} vale {seg['silueta_final']:.3f}. "
            "Valores cercanos a 0.5 indican grupos razonablemente separados, no perfectos: "
            "las entregas forman un continuo en distancia, pero el monto separa claramente "
            "los pedidos de reunión.")
        if seg["k"] != mejor:
            st.warning(f"Elegiste k = {seg['k']}, distinto del óptimo (k = {mejor}). "
                       "Compara cuántos segmentos son interpretables y accionables.")
    mostrar(G.fig_segmentos(d_seg, seg["centroides"]))
    st.subheader("Perfil y acción para cada segmento")
    tabla = perfil.sort_values("tiempo_entrega_min").rename(columns={
        "entregas": "Entregas", "distancia_km": "Distancia media (km)",
        "monto_pedido_mxn": "Monto medio (MXN)", "tiempo_entrega_min": "Tiempo medio (min)",
        "pct_tarde": "% fuera de meta", "pct_cena": "% en cena", "segmento": "Segmento",
        "acción": "Acción propuesta"})
    st.dataframe(tabla.set_index("Segmento").round(1))
    descr = {
        "Vecinos de la tienda": "Pedidos chicos y cercanos: casi siempre llegan a tiempo y dejan poco ingreso por viaje.",
        "Rutas lejanas": "Distancias largas con ticket normal: es donde la promesa de tiempo se rompe.",
        "Pedidos de reunión": "Pocos pedidos pero muy grandes: su preparación aprieta la cocina en la hora pico.",
    }
    for _, f in perfil.sort_values("tiempo_entrega_min").iterrows():
        st.markdown(f"**{f['segmento']}** — {descr.get(f['segmento'], 'Segmento intermedio.')}  \n"
                    f"➡️ *{f['acción']}*")

# ═════════════════════ CLIENTES (datos protegidos) ═══════════════════════
with tabs[6]:
    st.header("Clientes: se ven los datos, no las personas")
    st.info(
        "🔒 **Privacidad:** el nombre, teléfono y correo se muestran **parcialmente ocultos**, "
        "del domicilio solo aparece la **colonia** y cada cliente se identifica con un **seudónimo**. "
        "Los resultados por grupo se omiten si el grupo tiene menos de "
        f"{P.K_MINIMO} clientes.")
    res_cli = A.resumen_clientes(clean, meta)
    tabla_cli = P.proteger_clientes(clientes_all, res_cli)
    n_cli = len(tabla_cli)
    recurrentes = int((tabla_cli["Pedidos"] >= 2).sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Clientes distintos", n_cli)
    k2.metric("Clientes recurrentes (2+ pedidos)", f"{100 * recurrentes / n_cli:.0f} %")
    k3.metric("Pedidos por cliente (promedio)", f"{tabla_cli['Pedidos'].mean():.1f}")
    st.divider()

    st.subheader("¿En qué colonias se incumple más la meta?")
    por_col = (clean.merge(clientes_all[["cliente_id", "colonia"]], on="cliente_id")
               .groupby("colonia").agg(pedidos=("pedido_id", "count"),
                                       clientes=("cliente_id", "nunique"),
                                       pct_tarde=("tarde", "mean")))
    por_col["pct_tarde"] *= 100
    pequenas = por_col["clientes"] < P.K_MINIMO
    if pequenas.any():      # agrupar lo que identificaría a muy pocas personas
        otras = por_col[pequenas]
        fila = pd.Series({"pedidos": otras["pedidos"].sum(), "clientes": otras["clientes"].sum(),
                          "pct_tarde": (otras["pct_tarde"] * otras["pedidos"]).sum() / otras["pedidos"].sum()})
        por_col = pd.concat([por_col[~pequenas], fila.to_frame("Otras colonias").T])
    if len(por_col) >= 2:
        mostrar(G.fig_colonias(por_col))
    st.divider()

    st.subheader("Directorio de clientes (datos protegidos)")
    f1, f2 = st.columns([3, 1])
    buscar = f1.text_input("Buscar por seudónimo o colonia", placeholder="Ej. C-7F3A1B o Centro")
    top = f2.slider("Mostrar", 5, 50, 20, step=5)
    vista = tabla_cli.sort_values(["Pedidos", "Gasto_total_MXN"], ascending=False)
    if buscar:
        m = (vista["Cliente"].str.contains(buscar, case=False, regex=False)
             | vista["Colonia"].str.contains(buscar, case=False, regex=False))
        vista = vista[m]
    vista = vista.head(top).rename(columns={
        "Gasto_total_MXN": "Gasto total (MXN)", "Tiempo_medio_min": "Tiempo medio (min)",
        "Pct_fuera_de_meta": "% fuera de meta", "Ultimo_pedido": "Último pedido"})
    st.dataframe(vista, hide_index=True, use_container_width=True, column_config={
        "Gasto total (MXN)": st.column_config.NumberColumn(format="$%.0f"),
        "Tiempo medio (min)": st.column_config.NumberColumn(format="%.1f"),
        "% fuera de meta": st.column_config.NumberColumn(format="%.0f %%"),
        "Último pedido": st.column_config.DateColumn(format="DD-MMM-YYYY"),
    })
    st.caption("Ordenado por número de pedidos. Sin botón para descargar ni revelar datos completos.")
    with st.expander("¿Cómo se protege cada dato?"):
        st.dataframe(pd.DataFrame({
            "Dato": ["Nombre", "Teléfono", "Correo", "Domicilio", "Identificador"],
            "Ejemplo inventado (original)": ["Laura Pérez Díaz", "735 123 4567",
                                            "laura.perez@correo.example", "Hidalgo #120, Centro",
                                            "CL042"],
            "Lo que se muestra": [P.enmascarar_nombre("Laura Pérez Díaz"),
                                  P.enmascarar_telefono("7351234567"),
                                  P.enmascarar_correo("laura.perez@correo.example"),
                                  "Colonia Centro", P.seudonimo("CL042")],
        }), hide_index=True)

# ═════════════════════ RECOMENDACIÓN ═════════════════════════════════════
with tabs[7]:
    st.header("Recomendación para la gerencia")
    peor = perfil.sort_values("pct_tarde").iloc[-1]
    st.markdown(f"""
**1 · Resultado.** {pct_ok:.0f} % de las entregas llega en {meta} min; el tiempo medio es {clean['tiempo_entrega_min'].mean():.1f} min.

**2 · Comparación.** La cena cumple en {pct_ok_cena:.0f} % de los pedidos y la comida en {pct_ok_comida:.0f} %. La cena tarda en promedio **{t_res['dif']:.1f} min más** (IC 95 %: {t_res['ic'][0]:.1f}–{t_res['ic'][1]:.1f}). Los incidentes extremos se concentran en las cenas con lluvia.

**3 · Interpretación.** Cada km agrega ≈ {r_res['pendiente']:.1f} min, y el segmento *{peor['segmento']}* es el que más incumple ({peor['pct_tarde']:.0f} % fuera de meta).

**4 · Propuesta de acción.**
| Acción | Responsable | Plazo | Indicador de seguimiento |
|---|---|---|---|
| Repartidor adicional en cena (piloto, jueves a domingo) | Dueño / encargado de turno | 4 semanas | % de entregas dentro de meta en cena |
| Envío escalonado y promesa de 50 min en rutas lejanas | Encargado de caja | 2 semanas | Quejas por tardanza |
| Pedidos de reunión por preorden con descuento | Encargado de cocina | 3 semanas | % de pedidos grandes programados |
| Registro obligatorio de hora de entrega real (evita errores de captura) | Repartidores | Inmediato | % de tiempos < 5 min |

**5 · Decisión solicitada.** Aprobar el piloto de 4 semanas del repartidor adicional en cena y definir el presupuesto correspondiente.
""")
    c1, c2, c3 = st.columns(3)
    c1.success("**Lo que sabemos**\n\nLa cena es significativamente más lenta y la distancia explica cerca de la mitad del tiempo.")
    c2.warning("**Lo que aún no sabemos**\n\nSi la causa es el número de repartidores, el volumen de pedidos o el tráfico nocturno: en estos datos turno y repartidor van mezclados. Tampoco sabemos el costo del repartidor extra.")
    c3.info("**Cómo lo sabremos**\n\nCon el piloto de 4 semanas: comparar la cena con y sin repartidor adicional, misma metodología de este tablero.")
    st.caption("Los segmentos y las pruebas describen asociaciones; las acciones deben probarse y medirse antes de generalizarse.")
