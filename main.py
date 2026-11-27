"""PUNTO DE ACCESO ÚNICO: inicialización de FastAPI y declaración de endpoints."""
from fastapi import FastAPI

from models import (
    ArbolDecisionRequest, ArbolDecisionResponse,
    ClusterRequest, ClusterResponse,
    GeneticoRequest, GeneticoResponse,
)
import services

app = FastAPI(
    title="API RESTful de Inteligencia Artificial",
    description="Algoritmo Genético, Árbol de Decisión y Clustering K-Means.",
    version="1.0.0",
)


@app.get("/", tags=["General"])
def raiz():
    return {"estado": "activo", "documentacion": "/docs"}


@app.post("/genetico", response_model=GeneticoResponse, tags=["IA"])
def genetico(datos: GeneticoRequest):
    return services.ejecutar_genetico(
        datos.mensaje_oculto, datos.tam_poblacion, datos.max_generaciones,
        datos.prob_cruce, datos.prob_mutacion,
    )


@app.post("/arbol_decision", response_model=ArbolDecisionResponse, tags=["IA"])
def arbol_decision(datos: ArbolDecisionRequest):
    return services.predecir_riesgo(datos.model_dump())


@app.post("/cluster", response_model=ClusterResponse, tags=["IA"])
def cluster(datos: ClusterRequest):
    return services.ejecutar_kmeans(datos.datos, datos.k_clusters, datos.max_iteraciones)
