"""Kampus+ · Sugeridor de precio de materiales académicos usados.

El modelo (Random Forest de regresión) se entrenó en Colab con el dataset
limpio de Mercari y se guardó en modelo.joblib. Lo que predice aquí es
exactamente lo que se entrenó: mismas columnas, misma transformación log(1+precio).
"""
import joblib
import streamlit as st

import calculos

# ======================= TEXTOS (cámbialos aquí) =======================
TITULO = "Kampus+ · ¿A cuánto vender tu material usado?"
SUBTITULO = "Estimación de precio de reventa con un modelo de machine learning. Es una referencia, tú decides el precio final."
BOTON = "Sugerir precio"
AVISO = ("Modelo entrenado con anuncios de Mercari (EE. UU.). No incluye título ni descripción "
         "del producto, por eso el resultado es una guía aproximada.")
# =======================================================================

st.set_page_config(page_title="Kampus+ · Precio sugerido", page_icon="🎓")


@st.cache_resource          # el modelo se carga una sola vez y queda en memoria
def cargar_modelo():
    return joblib.load("modelo.joblib")


paquete = cargar_modelo()
campos = paquete["campos"]

ESTADOS = {1: "1 · Nuevo / como nuevo", 2: "2 · Muy bueno", 3: "3 · Bueno", 4: "4 · Aceptable", 5: "5 · Con desgaste"}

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
    caso = calculos.armar_caso(paquete, categoria, estado, marca, envio == "Yo (vendedor)")
    precio = calculos.predecir_precio(paquete, caso)
    minimo, maximo = calculos.rango(precio)
    st.metric("Precio sugerido", f"US$ {precio:,.2f}  (≈ S/ {calculos.a_soles(precio):,.2f})")
    st.write(f"Rango recomendado: **US$ {minimo:,.2f} – {maximo:,.2f}**  "
             f"(S/ {calculos.a_soles(minimo):,.2f} – {calculos.a_soles(maximo):,.2f})")

st.caption(AVISO)
