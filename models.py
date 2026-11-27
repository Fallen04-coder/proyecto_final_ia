"""Esquemas de validación Pydantic (Request / Response) de la API."""
from typing import List

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------- Genético
class GeneticoRequest(BaseModel):
    mensaje_oculto: str = Field(..., min_length=1, max_length=100,
                                description="Mensaje objetivo a reconstruir")
    tam_poblacion: int = Field(..., gt=10, le=500)
    max_generaciones: int = Field(..., gt=1, le=1000)
    prob_cruce: float = Field(..., ge=0.0, le=1.0)
    prob_mutacion: float = Field(..., ge=0.0, le=0.5)
    
    @field_validator("mensaje_oculto")
    @classmethod
    def mensaje_no_vacio(cls, valor: str) -> str:
        """Rechaza mensajes formados solo por espacios."""
        if not valor.strip():
            raise ValueError("El mensaje oculto no puede contener solo espacios")
        return valor

    model_config = {
        "json_schema_extra": {
            "example": {
                "mensaje_oculto": "IA EVOLUTIVA 2026",
                "tam_poblacion": 200,
                "max_generaciones": 500,
                "prob_cruce": 0.8,
                "prob_mutacion": 0.05,
            }
        }
    }


class GeneticoResponse(BaseModel):
    estado: str
    mensaje_oculto_objetivo: str
    solucion_obtenida: str
    aptitud_alcanzada: int
    generaciones_ejecutadas: int
    convergencia: bool
    historial_fitness_max: List[int]


# ------------------------------------------------------------ Árbol decisión
class ArbolDecisionRequest(BaseModel):
    edad: int = Field(..., ge=18, le=100)
    presion_sistolica: int = Field(..., ge=80, le=220)
    colesterol: int = Field(..., ge=100, le=500)
    frecuencia_max: int = Field(..., ge=60, le=220)
    angina_ejercicio: int = Field(..., ge=0, le=1, description="0 = no, 1 = sí")

    model_config = {
        "json_schema_extra": {
            "example": {
                "edad": 55,
                "presion_sistolica": 145,
                "colesterol": 240,
                "frecuencia_max": 130,
                "angina_ejercicio": 1,
            }
        }
    }


class ArbolDecisionResponse(BaseModel):
    estado: str
    paciente_evaluado: ArbolDecisionRequest
    clase_predicha: int
    diagnostico_texto: str
    probabilidad_riesgo: float
    nivel_riesgo: str


# ------------------------------------------------------------------ Cluster
class ClusterRequest(BaseModel):
    k_clusters: int = Field(..., ge=2, le=10)
    max_iteraciones: int = Field(..., gt=5, le=500)
    datos: List[List[float]] = Field(..., min_length=2)

    @model_validator(mode="after")
    def validar_matriz(self):
        if len(self.datos[0]) == 0:
            raise ValueError("Las filas de 'datos' no pueden estar vacías")
        dim = len(self.datos[0])
        if any(len(fila) != dim for fila in self.datos):
            raise ValueError("Todas las filas de 'datos' deben tener la misma longitud")
        if self.k_clusters > len(self.datos):
            raise ValueError("k_clusters no puede ser mayor al número de muestras")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "k_clusters": 2,
                "max_iteraciones": 100,
                "datos": [[25, 60], [27, 58], [80, 15], [82, 17], [26, 61]],
            }
        }
    }


class ClusterResponse(BaseModel):
    estado: str
    k_utilizado: int
    num_muestras: int
    centroides_finales: List[List[float]]
    etiquetas_asignadas: List[int]
    inercia_wcss: float
