"""Protección de datos personales de clientes (se usa antes de mostrar nada).

Regla del proyecto: el dashboard NUNCA muestra un dato personal completo.
  * nombre     -> primeras 2 letras del nombre + iniciales de apellidos  (Ma**** G. L.)
  * teléfono   -> solo los últimos 2 dígitos                              (*** *** **42)
  * correo     -> primera letra del usuario + dominio                     (m*****@gmail.com)
  * domicilio  -> solo la colonia; calle y número no se muestran
  * cliente_id -> seudónimo con hash y sal                                (C-7F3A1B)
Los datos de contacto reales solo existen en datos/clientes.csv (simulados);
las tablas que llegan a la pantalla pasan siempre por `proteger_clientes`.
"""
import hashlib
import pandas as pd

SAL = "INC-2505"          # con datos reales: guardar la sal fuera del repositorio
K_MINIMO = 5              # no se publica un agregado de menos de 5 clientes


def seudonimo(cliente_id: str) -> str:
    h = hashlib.sha256(f"{SAL}:{cliente_id}".encode()).hexdigest()[:6].upper()
    return f"C-{h}"


def enmascarar_nombre(nombre: str) -> str:
    partes = str(nombre).split()
    if not partes:
        return "—"
    primero = partes[0]
    visible = primero[:2] + "*" * max(len(primero) - 2, 2)
    iniciales = " ".join(p[0].upper() + "." for p in partes[1:])
    return f"{visible} {iniciales}".strip()


def enmascarar_telefono(tel: str) -> str:
    d = "".join(c for c in str(tel) if c.isdigit())
    if len(d) < 4:
        return "***"
    return f"*** *** **{d[-2:]}"


def enmascarar_correo(correo: str) -> str:
    if "@" not in str(correo):
        return "—"
    usuario, dominio = str(correo).split("@", 1)
    return f"{usuario[0]}{'*' * max(len(usuario) - 1, 3)}@{dominio}"


def proteger_clientes(clientes: pd.DataFrame, resumen: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una tabla lista para mostrar: solo datos enmascarados + métricas.

    clientes: datos de contacto (cliente_id, nombre, telefono, correo, calle, colonia).
    resumen:  métricas por cliente (cliente_id, pedidos, monto_total, ...).
    Las columnas sensibles originales (nombre, teléfono, correo, calle) NO salen de aquí.
    """
    d = clientes.merge(resumen, on="cliente_id", how="inner")
    salida = pd.DataFrame({
        "Cliente": d["cliente_id"].map(seudonimo),
        "Nombre": d["nombre"].map(enmascarar_nombre),
        "Teléfono": d["telefono"].map(enmascarar_telefono),
        "Correo": d["correo"].map(enmascarar_correo),
        "Colonia": d["colonia"],
    })
    for c in resumen.columns:
        if c != "cliente_id":
            salida[c] = d[c].values
    return salida


def sin_datos_personales(df: pd.DataFrame, clientes: pd.DataFrame) -> bool:
    """Prueba de seguridad: ¿algún valor sensible aparece tal cual en la tabla?"""
    texto = " ".join(df.astype(str).to_numpy().ravel())
    for col in ["nombre", "telefono", "correo", "calle"]:
        if any(v in texto for v in clientes[col].astype(str)):
            return False
    return True
