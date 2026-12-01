# Proyecto final · INC-2505 Análisis y exploración de datos
**Aristides Caballero Alfaro** · Unidades 5 y 6

**Situación propia:** reparto a domicilio de una pizzería de barrio.
**Pregunta de decisión:** ¿qué cambio operativo logra que más pedidos lleguen dentro del tiempo prometido y dónde conviene aplicarlo?
**Técnica de la Unidad 5 (solo una):** K-means con selección de k por coeficiente de silueta.

## Archivos
| Archivo | Para qué sirve |
|---|---|
| `app.py` | Dashboard Streamlit (lo que se publica y se expone) |
| `analisis.py` | Todo el análisis: descriptiva, Tukey, limpieza, t de Student, regresión, K-means |
| `privacidad.py` | Enmascara datos personales de clientes (nombre, teléfono, correo, domicilio → colonia, seudónimo con hash) y agrupa grupos con < 5 clientes |
| `datos/clientes.csv` | Clientes **simulados** (datos de contacto completos; solo se muestran enmascarados) |
| `graficas.py` | Figuras (estilo del material de storytelling: gris + un color de énfasis, títulos declarativos) |
| `datos/generar_datos.py` | Genera el CSV con semilla 2505 (reproducible) |
| `datos/entregas_pizzeria.csv` | Dataset (480 entregas, con nulos, errores de captura y atípicos diseñados) |
| `requirements.txt` | Dependencias para Streamlit Cloud |

## Probar localmente
```
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en línea (requisito 6: «publicado en línea»)
1. Crea un repositorio público en GitHub y sube **todo el contenido de esta carpeta** (con `datos/`).
2. Entra a https://share.streamlit.io con tu cuenta de GitHub → **Create app**.
3. Elige el repositorio, rama `main`, archivo principal `app.py` → **Deploy**.
4. Copia la URL pública (`https://….streamlit.app`) y entrégala.

## Dónde se cumple cada punto de la rúbrica
| # | Requisito (peso) | Dónde está | Nivel alcanzado |
|---|---|---|---|
| 1 | Situación y datos (10) | Pestaña «1 · Situación y datos» | Tipos de datos y fuente; riesgo ético; **protocolo de 6 puntos**; justificación de por qué el dataset sirve |
| 2 | Descriptiva y exploratoria (10) | Pestaña «2 · Exploración» | Media, mediana, desviación, rango; histograma + caja; Tukey; **anomalías propias** (53 % de los atípicos en cena con lluvia, que es 17 % de los pedidos); **comparación por turno/lluvia** con conclusión accionable |
| 3 | Preparación y limpieza (15) | Pestaña «3 · Limpieza» | Mediana, capping, z-score y min-max; **tabla de justificación**; **antes vs. después** |
| 4 | Inferencial (10) | Pestaña «4 · Inferencia» | t de Student + IC 95 %; regresión + Pearson; hipótesis propias; **supuestos (Levene, Shapiro, Welch, Spearman) y limitaciones** |
| 5 | K-means (15) | Pestaña «5 · Segmentos» | k = 3 por silueta (0.475); **segmentos nombrados con lenguaje del negocio**; **una acción distinta por segmento** |
| 1b | Privacidad de clientes | Pestaña «👥 Clientes» + `privacidad.py` | Datos visibles pero protegidos: enmascarado, solo colonia, seudónimo, agregación mínima k = 5, sin descarga |
| 6 | Dashboard (40) | `app.py` completo | Filtros interactivos (turno, lluvia, periodo, meta, k); **storytelling**: títulos declarativos, KPIs con contexto, flujo resultado→comparación→interpretación→propuesta→decisión; **recomendación sustentada** |

## 🔒 Privacidad de clientes
* En el dashboard nunca aparece un dato personal completo: nombre `Ma**** G. L.`, teléfono `*** *** **42`, correo `m*****@dominio`, domicilio solo como colonia y cliente como seudónimo `C-7F3A1B`.
* `privacidad.sin_datos_personales()` comprueba que ningún valor sensible salga tal cual en una tabla.
* **Con datos reales:** no subas `clientes.csv` a un repositorio público (el enmascarado protege la pantalla, no el archivo). Guarda los contactos fuera del repo (Secrets de Streamlit o base de datos) y cambia la `SAL` de `privacidad.py`.

## ⚠️ Antes de entregar (importante)
* **Nivel «Original» (puntos 1, 3):** pide situación y datos *propios*. Los datos de este proyecto son **simulados**
  (y el dashboard lo declara). Si tienes acceso a una situación real o más cercana a ti (un negocio familiar,
  tu trabajo, tu escuela), reemplaza `datos/entregas_pizzeria.csv` conservando los nombres de columnas, o pídeme
  que lo adapte. Si lo entregas tal cual, preséntalo como un caso simulado diseñado por ti.
* **Nivel «Comprendido» del punto 6:** tendrás que explicar tu código. Lee `analisis.py` (≈ 200 líneas) y el guion de abajo.
* Verifica que la URL pública abra en una ventana de incógnito antes de la exposición.

## Guion de exposición (≈ 8 min, arco narrativo del material de la Unidad 6)
1. **Trama (1 min):** pizzería de barrio, promesa de tiempo, quejas nocturnas. Muestra el titular del dashboard.
2. **Datos y ética (1 min):** qué variables hay, qué NO se guarda, por qué los repartidores aparecen como R1–R5.
3. **Detonante (1.5 min):** exploración — atípicos con Tukey, se concentran en cena con lluvia; errores de captura de 1–4 min.
4. **Acción creciente (2 min):** limpieza (¿por qué mediana, capping y z-score?; r sube de 0.59 a 0.70) → t de Student (cena +6.2 min, IC 4.1–8.3) → regresión (+4.7 min por km).
5. **Clímax (1 min):** K-means, silueta con k = 3, tres tipos de entrega; prueba el filtro de turno/k en vivo.
6. **Resolución (1.5 min):** recomendación: piloto de repartidor extra en cena; qué sabemos / qué no sabemos / cómo lo sabremos.

**Preguntas probables:** ¿Por qué Student y no Welch? (Levene p = 0.83 y Welch coincide.) ¿Por qué no se eliminaron los atípicos? (son incidentes reales; capping conserva las filas.) ¿Por qué k = 3 si la silueta es 0.475? (es el máximo entre k = 2–6 y los grupos son interpretables.) ¿Correlación es causalidad? (no: turno y repartidor van mezclados; por eso el piloto.)
