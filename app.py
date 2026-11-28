# -*- coding: utf-8 -*-
"""Kampus+ | App de sugerencia de precio para productos universitarios de segunda mano.

Archivos que necesita en la misma carpeta: modelo.joblib y requirements.txt (los genera el cuaderno 3).
Los datos con los que se entrenó el modelo son SINTÉTICOS (simulados).
"""
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

RUTA_MODELO = Path(__file__).parent / "modelo.joblib"
TIPOS_VENDEDOR = ["Estudiante", "Egresado", "Tienda", "Otro"]


@st.cache_resource
def cargar_paquete():
    return joblib.load(RUTA_MODELO)


def redondear(v):
    """Redondea a múltiplos de 5 soles (10 si pasa de 1,000) para que la sugerencia se vea natural."""
    paso = 10 if v >= 1000 else 5
    return int(round(v / paso) * paso)


def sugerir(paquete, d):
    """Devuelve el precio sugerido y el rango del 80% a partir de los datos del anuncio (diccionario d)."""
    hoy = date.today()
    cat, marca, modelo = d["categoria"], d["marca"], d["modelo"]
    item = paquete["catalogo"][cat][marca][modelo]
    es_libro = cat == "Libros y textos"
    anio_ed = d.get("anio_edicion") if es_libro else None
    fila = {
        "categoria": cat, "subcategoria": item["subcategoria"], "marca": marca, "modelo": modelo,
        "estado": d["estado"], "tipo_vendedor": d["tipo_vendedor"], "universidad": d["universidad"],
        "ciudad": paquete["universidades"].get(d["universidad"], "Lima"),
        "antiguedad_meses": float(d["antiguedad_meses"]),
        "ram_gb": d.get("ram_gb", np.nan), "almacenamiento_gb": d.get("almacenamiento_gb", np.nan),
        "edicion": d.get("edicion", np.nan) if es_libro else np.nan,
        "anio_edicion": anio_ed if es_libro else np.nan,
        "anios_desde_edicion": (hoy.year - anio_ed) if es_libro and anio_ed else np.nan,
        "es_fotocopia": int(bool(d.get("es_fotocopia", False))),
        "es_ingles": int(bool(d.get("es_ingles", False))),
        "tiene_lte": int(bool(d.get("tiene_lte", False))),
        "mes": hoy.month,
        "t_meses": min(paquete["t_max"], (hoy.year - 2024) * 12 + hoy.month - 1),
        "precio_nuevo_ref": d.get("precio_nuevo_ref") if d.get("precio_nuevo_ref") else np.nan,
        "titulo_norm": f"{marca} {modelo} {d['estado']}".lower(),
    }
    X = pd.DataFrame([fila])[paquete["entradas"]]
    pred_log = float(paquete["modelo"].predict(X)[0])
    lo, hi = paquete["intervalos"].get(cat, paquete["intervalo_global"])
    precio = float(np.exp(pred_log))
    comp = paquete["comparables"].get(f"{modelo}|{d['estado']}|{int(bool(d.get('es_fotocopia', False)))}")
    return {"precio": redondear(precio), "bajo": redondear(precio * np.exp(lo)),
            "alto": redondear(precio * np.exp(hi)), "comparables": comp}


def main():
    st.set_page_config(page_title="Kampus+ | Sugerencia de precio", page_icon="🎓", layout="centered")
    st.title("Kampus+")
    st.subheader("¿A cuánto publico mi producto?")
    st.info("Demostración con datos sintéticos (simulados). Los precios que ves son de ejemplo y no "
            "representan el mercado peruano real.")

    try:
        paquete = cargar_paquete()
    except Exception as e:
        st.error("No se pudo abrir modelo.joblib. Revisa que esté en la misma carpeta que app.py y que "
                 "requirements.txt tenga la versión de scikit-learn con la que se creó el modelo.")
        st.exception(e)
        st.stop()

    catalogo = paquete["catalogo"]
    st.write("Cuéntanos qué vendes y te sugerimos un precio con su rango. Es una ayuda: el precio final "
             "lo decides tú.")

    c1, c2 = st.columns(2)
    categoria = c1.selectbox("Categoría", sorted(catalogo))
    marca = c2.selectbox("Marca o autor", sorted(catalogo[categoria]))
    modelo = st.selectbox("Modelo o título", sorted(catalogo[categoria][marca]))
    item = catalogo[categoria][marca][modelo]

    c3, c4 = st.columns(2)
    estado = c3.selectbox("Estado", paquete["estados"], index=3)
    antiguedad = c4.slider("Meses de uso", 0, 96, 12, help="0 si es nuevo.")

    datos = {"categoria": categoria, "marca": marca, "modelo": modelo, "estado": estado,
             "antiguedad_meses": antiguedad}

    if item["ram_gb"] or item["almacenamiento_gb"]:
        c5, c6 = st.columns(2)
        if item["ram_gb"]:
            datos["ram_gb"] = c5.selectbox("Memoria RAM (GB)", item["ram_gb"])
        if item["almacenamiento_gb"]:
            datos["almacenamiento_gb"] = c6.selectbox("Almacenamiento (GB)", item["almacenamiento_gb"])
    if item["tiene_lte"]:
        datos["tiene_lte"] = st.checkbox("Con chip de datos (LTE)")
    if categoria == "Libros y textos":
        c7, c8 = st.columns(2)
        if item["edicion"]:
            datos["edicion"] = c7.selectbox("Edición", item["edicion"], index=len(item["edicion"]) - 1)
        if item["anio_edicion"]:
            a0, a1 = min(item["anio_edicion"]), max(item["anio_edicion"])
            datos["anio_edicion"] = c8.slider("Año de la edición", a0, a1, a1) if a0 < a1 else a0
        datos["es_fotocopia"] = st.checkbox("Es una fotocopia anillada")
        datos["es_ingles"] = st.checkbox("Está en inglés")

    c9, c10 = st.columns(2)
    datos["tipo_vendedor"] = c9.selectbox("Quién vende", TIPOS_VENDEDOR)
    datos["universidad"] = c10.selectbox("Universidad", sorted(paquete["universidades"]))
    ref = item.get("precio_nuevo_ref")
    nuevo = st.number_input("Precio de nuevo en soles (opcional)", min_value=0, value=0, step=10,
                            help="Déjalo en 0 si no lo sabes." + (f" En la base de ejemplo ronda S/ {ref:,.0f}." if ref else ""))
    datos["precio_nuevo_ref"] = nuevo if nuevo > 0 else None

    if st.button("Sugerir precio", type="primary"):
        r = sugerir(paquete, datos)
        st.success(f"Precio sugerido: S/ {r['precio']:,}")
        st.write(f"Rango razonable: de S/ {r['bajo']:,} a S/ {r['alto']:,}. El rango está calculado para "
                 "incluir el precio publicado en 8 de cada 10 anuncios parecidos de la base de ejemplo.")
        c = r["comparables"]
        if c and c["n"] >= 5:
            st.write(f"En la base de ejemplo hay {int(c['n'])} anuncios de este modelo en este estado: la mitad "
                     f"se publicó entre S/ {c['p25']:,.0f} y S/ {c['p75']:,.0f} (mediana S/ {c['mediana']:,.0f}).")
        st.caption("En los datos de ejemplo, los anuncios publicados por encima de lo típico se vendían menos "
                   "y más lento.")

    with st.expander("Cómo funciona"):
        st.write("El modelo aprendió de decenas de miles de anuncios simulados de productos universitarios. "
                 "Mira el modelo o título, el estado, los meses de uso y las características técnicas, y estima "
                 "cuánto pedirían en promedio por un producto parecido. El rango sale de los errores que el modelo "
                 "cometió en datos que no había visto.")
        st.write(f"Modelo usado: {paquete['nombre_modelo']}. Entrenado con scikit-learn {paquete['sklearn']}.")
        st.write("Límites: los datos son sintéticos; el modelo no conoce marcas o modelos que no están en las "
                 "listas; el precio sugerido no garantiza la venta.")


if __name__ == "__main__":
    main()
