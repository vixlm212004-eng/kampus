"""Kampus+ · Sugeridor de precio de materiales académicos usados.

El modelo (Random Forest de regresión) se entrenó en Colab con el dataset
limpio de Mercari y se guardó en modelo.joblib. Lo que predice aquí es
exactamente lo que se entrenó: mismas columnas, misma transformación log(1+precio).
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ======================= TEXTOS (cámbialos aquí) =======================
TITULO = "Kampus+ · ¿A cuánto vender tu material usado?"
SUBTITULO = "Estimación de precio de reventa con un modelo de machine learning. Es una referencia, tú decides el precio final."
BOTON = "Sugerir precio"
AVISO = ("Modelo entrenado con anuncios de Mercari (EE. UU.). No incluye título ni descripción "
         "del producto, por eso el resultado es una guía aproximada.")
TIPO_CAMBIO = 3.75      # S/ por US$ (referencial)
MARGEN = 0.25           # el rango sugerido es ±25 % alrededor del precio estimado
# =======================================================================

st.set_page_config(page_title="Kampus+ · Precio sugerido", page_icon="🎓")


@st.cache_resource          # el modelo se carga una sola vez y queda en memoria
def cargar_modelo():
    return joblib.load("modelo.joblib")


paquete = cargar_modelo()
modelo = paquete["modelo"]
COLUMNAS = paquete["columnas"]       # columnas en el orden del entrenamiento
campos = paquete["campos"]

ESTADOS = {1: "1 · Nuevo / como nuevo", 2: "2 · Muy bueno", 3: "3 · Bueno", 4: "4 · Aceptable", 5: "5 · Con desgaste"}


def armar_caso(categoria, estado, marca, envio_vendedor):
    """Convierte lo que escribe el usuario en una fila con las columnas del entrenamiento."""
    fila = pd.DataFrame([{
        "categoria": categoria,
        "estado": int(estado),
        "marca": marca,
        "envio_lo_paga_vendedor": int(envio_vendedor),
    }])
    codif = pd.get_dummies(fila, columns=["categoria", "marca"], dtype=int)
    return codif.reindex(columns=COLUMNAS, fill_value=0)     # lo que falte se rellena con 0


st.title(TITULO)
st.caption(SUBTITULO)

with st.form("producto"):          # solo calcula al pulsar el botón
    categoria = st.selectbox("Categoría", campos["categorias"])
    marca = st.selectbox("Marca", campos["marcas"], index=campos["marcas"].index("sin marca"))
    estado = st.select_slider("Estado del producto", options=campos["estados"],
                              value=3, format_func=lambda k: ESTADOS[k])
    envio = st.radio("¿Quién paga el envío?", ["El comprador", "Yo (vendedor)"], horizontal=True)
    enviar = st.form_submit_button(BOTON)

if enviar:
    caso = armar_caso(categoria, estado, marca, envio == "Yo (vendedor)")
    precio = float(np.expm1(modelo.predict(caso)[0]))        # el modelo predice log(1+precio)
    minimo, maximo = precio * (1 - MARGEN), precio * (1 + MARGEN)
    st.metric("Precio sugerido", f"US$ {precio:,.2f}  (≈ S/ {precio * TIPO_CAMBIO:,.2f})")
    st.write(f"Rango recomendado: **US$ {minimo:,.2f} – {maximo:,.2f}**  "
             f"(S/ {minimo * TIPO_CAMBIO:,.2f} – {maximo * TIPO_CAMBIO:,.2f})")

st.caption(AVISO)
