import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from datetime import date
import pandas as pd

# -----------------------------------------------------------------
# 1. IMPORTAR TODAS LAS FUNCIONES DE TU LÓGICA
# -----------------------------------------------------------------
# Asegúrate de que 'model_logic.py' esté en la misma carpeta
# y contenga las funciones 'get_income_recommendation' y 'TIPS_POR_INGRESO'
# que te di en el paso anterior.
from model_logic import (
    train_kmeans_model, 
    get_recommendation, 
    TRAINING_CSV_NAME,
    get_income_recommendation  # <-- Importamos la nueva función
)


# -----------------------------------------------------------------
# 2. MODELOS DE DATOS (PYDANTIC)
# -----------------------------------------------------------------

# Modelo para el endpoint /predict
class Transaction(BaseModel):
    # id_usuario: int  <-- (Eliminado, como acordamos)
    fecha: date
    monto: float
    categoria: str
    tipo: str

# Modelo para el nuevo endpoint /recommend/income
class IncomeTrigger(BaseModel):
    tipo: str  # Esperará un JSON como {"tipo": "INGRESO"}


# -----------------------------------------------------------------
# 3. INICIALIZACIÓN DE LA APP Y CORS
# -----------------------------------------------------------------
app = FastAPI(
    title="API de Recomendaciones Financieras",
    description="Una API para obtener arquetipos y predicciones de gasto para jóvenes."
)

# HABILITAR CORS
# (Estas son las URLs que definiste, lo cual es correcto)
origins = [
    "http://localhost:5173",  # tu app Vue (Vite)
    "http://127.0.0.1:5173"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------
# 4. ESTADO GLOBAL Y ARRANQUE DEL SERVIDOR
# -----------------------------------------------------------------

# Variables para guardar el modelo en memoria
modelo_entrenado = None
mapa_clusters = None


@app.on_event("startup")
def cargar_modelo():
    """
    Se ejecuta una vez al iniciar el servidor (uvicorn).
    Carga el CSV de entrenamiento y entrena el modelo K-Means.
    """
    global modelo_entrenado, mapa_clusters
    print("Iniciando servidor... Cargando y entrenando modelo.")
    try:
        # El ENTRENAMIENTO (FASE 1) no cambia y SÍ necesita el id_usuario del CSV
        df_entrenamiento = pd.read_csv(TRAINING_CSV_NAME) 
        df_entrenamiento['fecha'] = pd.to_datetime(df_entrenamiento['fecha'])
        modelo_entrenado, mapa_clusters = train_kmeans_model(df_entrenamiento)
    except FileNotFoundError:
        print(f"ERROR CRÍTICO: No se encontró el archivo de entrenamiento '{TRAINING_CSV_NAME}'. El servidor no puede iniciar.")
        raise RuntimeError(f"El archivo de entrenamiento {TRAINING_CSV_NAME} es necesario para iniciar.")


# -----------------------------------------------------------------
# 5. ENDPOINTS DE LA API
# -----------------------------------------------------------------

@app.post("/predict", summary="Obtener recomendación de arquetipo y pronóstico")
def predict_archetype(transactions: List[Transaction]):
    """
    Recibe una lista de transacciones (gastos e ingresos)
    y devuelve el análisis de arquetipo y pronóstico de gasto.
    """
    if modelo_entrenado is None or mapa_clusters is None:
        raise HTTPException(status_code=503, detail="El modelo no está listo. Por favor, intente de nuevo en unos momentos.")
    
    if not transactions:
        raise HTTPException(status_code=400, detail="La lista de transacciones no puede estar vacía.")

    # Convertir los objetos Pydantic a una lista de diccionarios
    new_data_list = [t.model_dump() for t in transactions]
    
    # Llamar a la versión MODIFICADA de get_recommendation (sin ID)
    recomendacion = get_recommendation(modelo_entrenado, mapa_clusters, new_data_list)
    
    return recomendacion


@app.post("/recommend/income", summary="Obtener consejo al registrar un ingreso")
def recommend_for_income(trigger: IncomeTrigger):
    """
    Recibe un trigger simple para confirmar un ingreso y devuelve 
    consejos para ahorrar e incentivar más ingresos.
    
    El JSON esperado es:
    {
        "tipo": "INGRESO"
    }
    """
    # Validamos que el trigger sea el esperado
    if trigger.tipo.upper() != "INGRESO":
         raise HTTPException(status_code=400, detail="El tipo debe ser 'INGRESO'")
    
    # Llamamos a la nueva función de lógica (que no necesita parámetros)
    recomendacion = get_income_recommendation()
    
    return recomendacion

if __name__ == "__main__":
    # Usando el puerto 5000 que me confirmaste
    print("Para iniciar el servidor, usa el comando: uvicorn api:app --reload --port 5000")
    print("Una vez iniciado, abre tu navegador en http://127.0.0.1:5000/docs")