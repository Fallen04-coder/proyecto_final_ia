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


@app.get("/", tags=["General"], summary="Estado de la API")
def raiz():
    """Confirma que la API está activa e indica dónde está la documentación."""
    return {"estado": "activo", "documentacion": "/docs"}


@app.post(
    "/genetico",
    response_model=GeneticoResponse,
    tags=["IA"],
    summary="Reconstruir un mensaje oculto con un algoritmo genético",
)
def genetico(datos: GeneticoRequest):
    """Evoluciona una población de textos hasta reconstruir el mensaje objetivo.

    Devuelve la solución obtenida, la aptitud alcanzada, las generaciones
    ejecutadas y el historial de la mejor aptitud por generación.
    """
    return services.ejecutar_genetico(
        datos.mensaje_oculto, datos.tam_poblacion, datos.max_generaciones,
        datos.prob_cruce, datos.prob_mutacion,
    )


@app.post(
    "/arbol_decision",
    response_model=ArbolDecisionResponse,
    tags=["IA"],
    summary="Predecir riesgo de afección cardiaca con un árbol de decisión",
)
def arbol_decision(datos: ArbolDecisionRequest):
    """Evalúa el perfil clínico de un paciente.

    Devuelve la clase predicha (0 = sano, 1 = riesgo), el diagnóstico en
    texto, la probabilidad de riesgo y el nivel de riesgo (Bajo, Medio o Alto).
    """
    return services.predecir_riesgo(datos.model_dump())


@app.post(
    "/cluster",
    response_model=ClusterResponse,
    tags=["IA"],
    summary="Agrupar datos con K-Means",
)
def cluster(datos: ClusterRequest):
    """Agrupa una matriz de puntos en K clusters.

    Devuelve los centroides finales, la etiqueta de cada muestra y la
    inercia WCSS.
    """
    return services.ejecutar_kmeans(datos.datos, datos.k_clusters, datos.max_iteraciones)