import json
from datetime import datetime

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

TAMANO = 128

st.set_page_config(page_title="AgroCloud AI", layout="centered")


# ---------- Protocolos de acción por cada clase ----------
PROTOCOLOS = {
    "Pepper__bell___Bacterial_spot": {
        "cultivo": "Chile pimiento",
        "estado": "Mancha bacteriana",
        "urgencia": "Alta",
        "tratamiento": [
            "Retirar y destruir las hojas con manchas (no dejarlas en el suelo).",
            "Aplicar un bactericida a base de cobre siguiendo la etiqueta del producto.",
            "Evitar el riego por aspersión; regar al pie de la planta.",
        ],
        "prevencion": [
            "Usar semilla certificada y libre de enfermedad.",
            "Rotar el cultivo con plantas que no sean solanáceas por 2 a 3 años.",
            "Desinfectar las herramientas después de trabajar en plantas enfermas.",
        ],
    },
    "Pepper__bell___healthy": {
        "cultivo": "Chile pimiento",
        "estado": "Sana",
        "urgencia": "Ninguna",
        "tratamiento": ["No requiere tratamiento."],
        "prevencion": [
            "Revisar las hojas una vez por semana.",
            "Mantener buen drenaje y una fertilización balanceada.",
        ],
    },
    "Potato___Early_blight": {
        "cultivo": "Papa",
        "estado": "Tizón temprano (Alternaria)",
        "urgencia": "Media",
        "tratamiento": [
            "Eliminar las hojas bajas con manchas en forma de anillos.",
            "Aplicar fungicida preventivo (clorotalonil o mancozeb) según la etiqueta.",
        ],
        "prevencion": [
            "Rotar cultivos y eliminar restos de la cosecha anterior.",
            "Fertilizar correctamente; las plantas débiles se enferman más.",
        ],
    },
    "Potato___Late_blight": {
        "cultivo": "Papa",
        "estado": "Tizón tardío (Phytophthora)",
        "urgencia": "Crítica",
        "tratamiento": [
            "Actuar de inmediato: se propaga muy rápido con humedad.",
            "Arrancar y destruir las plantas muy afectadas, lejos del cultivo.",
            "Aplicar fungicida sistémico (por ejemplo metalaxil + mancozeb) según la etiqueta.",
        ],
        "prevencion": [
            "Vigilar el cultivo en épocas de lluvia y neblina.",
            "Usar variedades tolerantes y tubérculo semilla sano.",
        ],
    },
    "Potato___healthy": {
        "cultivo": "Papa",
        "estado": "Sana",
        "urgencia": "Ninguna",
        "tratamiento": ["No requiere tratamiento."],
        "prevencion": [
            "Monitorear el cultivo en temporada de lluvia.",
            "Mantener el campo libre de malezas.",
        ],
    },
    "Tomato_Bacterial_spot": {
        "cultivo": "Tomate",
        "estado": "Mancha bacteriana",
        "urgencia": "Alta",
        "tratamiento": [
            "Retirar las hojas afectadas y sacarlas del área de cultivo.",
            "Aplicar productos a base de cobre según la etiqueta.",
            "No trabajar las plantas cuando estén mojadas.",
        ],
        "prevencion": [
            "Usar semilla y plántulas sanas.",
            "Riego por goteo en lugar de aspersión.",
        ],
    },
    "Tomato_Early_blight": {
        "cultivo": "Tomate",
        "estado": "Tizón temprano (Alternaria)",
        "urgencia": "Media",
        "tratamiento": [
            "Podar las hojas bajas con manchas de anillos concéntricos.",
            "Aplicar fungicida (clorotalonil o mancozeb) según la etiqueta.",
        ],
        "prevencion": [
            "Colocar cobertura (mulch) para evitar que el suelo salpique las hojas.",
            "Rotar cultivos y dejar buena distancia entre plantas.",
        ],
    },
    "Tomato_Late_blight": {
        "cultivo": "Tomate",
        "estado": "Tizón tardío (Phytophthora)",
        "urgencia": "Crítica",
        "tratamiento": [
            "Actuar de inmediato: puede destruir el cultivo en pocos días.",
            "Eliminar y destruir las plantas muy afectadas.",
            "Aplicar fungicida sistémico según la etiqueta y avisar a los vecinos productores.",
        ],
        "prevencion": [
            "Evitar exceso de humedad y mojar el follaje.",
            "Revisar el cultivo con más frecuencia en temporada lluviosa.",
        ],
    },
    "Tomato_Leaf_Mold": {
        "cultivo": "Tomate",
        "estado": "Moho de la hoja",
        "urgencia": "Media",
        "tratamiento": [
            "Retirar las hojas con manchas amarillas y moho por debajo.",
            "Mejorar la ventilación (sobre todo en invernadero).",
            "Aplicar fungicida recomendado si el problema avanza.",
        ],
        "prevencion": [
            "Mantener la humedad relativa por debajo de 85%.",
            "No sembrar las plantas demasiado juntas.",
        ],
    },
    "Tomato_Septoria_leaf_spot": {
        "cultivo": "Tomate",
        "estado": "Mancha foliar por Septoria",
        "urgencia": "Media",
        "tratamiento": [
            "Eliminar las hojas inferiores con pequeñas manchas circulares.",
            "Aplicar fungicida (clorotalonil o a base de cobre) según la etiqueta.",
        ],
        "prevencion": [
            "Eliminar malezas y restos de plantas.",
            "Regar temprano y al pie de la planta.",
        ],
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "cultivo": "Tomate",
        "estado": "Araña roja (ácaros)",
        "urgencia": "Media",
        "tratamiento": [
            "Lavar el envés de las hojas con agua a presión.",
            "Aplicar jabón potásico o aceite de neem.",
            "Si la plaga es fuerte, usar un acaricida autorizado.",
        ],
        "prevencion": [
            "Revisar el envés de las hojas en épocas secas y calurosas.",
            "Evitar el polvo y el estrés por falta de agua.",
        ],
    },
    "Tomato__Target_Spot": {
        "cultivo": "Tomate",
        "estado": "Mancha de diana (Corynespora)",
        "urgencia": "Media",
        "tratamiento": [
            "Retirar las hojas afectadas.",
            "Aplicar fungicida recomendado según la etiqueta.",
        ],
        "prevencion": [
            "Mejorar la ventilación con podas.",
            "Rotar cultivos y eliminar restos de cosecha.",
        ],
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "cultivo": "Tomate",
        "estado": "Virus del rizado amarillo (TYLCV)",
        "urgencia": "Crítica",
        "tratamiento": [
            "No tiene cura: arrancar y destruir las plantas infectadas.",
            "Controlar la mosca blanca, que es la que transmite el virus.",
        ],
        "prevencion": [
            "Usar malla antiinsectos en semilleros.",
            "Sembrar variedades resistentes a TYLCV.",
            "Colocar trampas amarillas pegajosas.",
        ],
    },
    "Tomato__Tomato_mosaic_virus": {
        "cultivo": "Tomate",
        "estado": "Virus del mosaico",
        "urgencia": "Alta",
        "tratamiento": [
            "No tiene cura: eliminar las plantas infectadas.",
            "Lavarse las manos y desinfectar herramientas antes de tocar otras plantas.",
        ],
        "prevencion": [
            "Usar semilla certificada.",
            "No fumar ni manipular tabaco cerca del cultivo.",
        ],
    },
    "Tomato_healthy": {
        "cultivo": "Tomate",
        "estado": "Sana",
        "urgencia": "Ninguna",
        "tratamiento": ["No requiere tratamiento."],
        "prevencion": [
            "Seguir revisando las hojas cada semana.",
            "Mantener riego y fertilización adecuados.",
        ],
    },
}


# ---------- Cargar el modelo una sola vez ----------
@st.cache_resource
def cargar_modelo():
    modelo = tf.keras.models.load_model("modelo.keras")
    with open("clases.json") as archivo:
        clases = json.load(archivo)
    return modelo, clases


def preparar_imagen(imagen):
    imagen = imagen.convert("RGB").resize((TAMANO, TAMANO))
    arreglo = np.array(imagen) / 255.0
    return np.expand_dims(arreglo, axis=0)


def crear_reporte(info, confianza):
    fecha = datetime.now().strftime("%d/%m/%Y %H:%M")
    texto = "REPORTE AGROCLOUD AI\n"
    texto += f"Fecha: {fecha}\n\n"
    texto += f"Cultivo: {info['cultivo']}\n"
    texto += f"Diagnóstico: {info['estado']}\n"
    texto += f"Confianza: {confianza:.1f}%\n"
    texto += f"Nivel de urgencia: {info['urgencia']}\n\n"
    texto += "Tratamiento recomendado:\n"
    for paso in info["tratamiento"]:
        texto += f"- {paso}\n"
    texto += "\nPrevención:\n"
    for paso in info["prevencion"]:
        texto += f"- {paso}\n"
    texto += "\nNota: este reporte es una guía. Consulte a un agrónomo antes de aplicar productos.\n"
    return texto


# ---------- Interfaz ----------
st.title("AgroCloud AI")
st.subheader("Diagnóstico inteligente de cultivos")
st.write(
    "Sube la foto de una hoja de **tomate, papa o chile pimiento**. "
    "El sistema te dirá si está sana o qué enfermedad tiene, y qué hacer."
)

with st.sidebar:
    st.header("Acerca del proyecto")
    st.write("Modelo CNN entrenado en Google Colab con el dataset PlantVillage (15 clases).")
    st.write("**Cultivos:** tomate, papa y chile pimiento.")
    st.write("**Consejos para la foto:**")
    st.write("- Una sola hoja, bien iluminada.")
    st.write("- Fondo sencillo.")
    st.write("- Que la hoja ocupe casi toda la imagen.")
    st.caption("Computación en la Nube - Ing. Asalia Zavala")

modelo, clases = cargar_modelo()

archivo = st.file_uploader("Selecciona una imagen", type=["jpg", "jpeg", "png"])

if archivo is not None:
    imagen = Image.open(archivo)
    st.image(imagen, caption="Imagen subida", width=350)

    if st.button("Diagnosticar", type="primary"):
        with st.spinner("Analizando la hoja..."):
            resultado = modelo.predict(preparar_imagen(imagen), verbose=0)[0]

        indice = int(np.argmax(resultado))
        clase = clases[indice]
        confianza = float(resultado[indice]) * 100
        info = PROTOCOLOS[clase]

        st.divider()
        st.header("Resultado")

        col1, col2, col3 = st.columns(3)
        col1.metric("Cultivo", info["cultivo"])
        col2.metric("Confianza", f"{confianza:.1f}%")
        col3.metric("Urgencia", info["urgencia"])

        if info["urgencia"] == "Ninguna":
            st.success(f"La hoja está **{info['estado'].lower()}**.")
        elif info["urgencia"] == "Media":
            st.warning(f"Se detectó: **{info['estado']}**")
        else:
            st.error(f"Se detectó: **{info['estado']}** - atender lo antes posible.")

        if confianza < 60:
            st.info(
                "La confianza es baja. Intenta con otra foto más clara "
                "o verifica que sea una hoja de tomate, papa o chile."
            )

        st.subheader("Protocolo de acción")
        st.markdown("**Tratamiento recomendado**")
        for paso in info["tratamiento"]:
            st.write(f"- {paso}")

        st.markdown("**Prevención**")
        for paso in info["prevencion"]:
            st.write(f"- {paso}")

        st.subheader("Otras posibilidades")
        top3 = np.argsort(resultado)[::-1][:3]
        for i in top3:
            otra = PROTOCOLOS[clases[i]]
            st.write(f"{otra['cultivo']} - {otra['estado']}")
            st.progress(float(resultado[i]))

        st.download_button(
            "Descargar reporte",
            data=crear_reporte(info, confianza),
            file_name="reporte_agrocloud.txt",
            on_click="ignore",
        )

        st.caption("Este diagnóstico es una guía. Consulte a un agrónomo antes de aplicar productos químicos.")
