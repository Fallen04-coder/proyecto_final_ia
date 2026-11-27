"""Lógica de negocio: Algoritmo Genético, Árbol de Decisión y K-Means."""
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

SEED = 10

# =====================================================================
# 1) ALGORITMO GENÉTICO — reconstrucción de un mensaje oculto
# =====================================================================
GENES = [chr(c) for c in range(32, 127)] + list("áéíóúüñÁÉÍÓÚÜÑ¿¡")


def _aptitud(individuo: List[str], objetivo: str) -> int:
    return sum(1 for a, b in zip(individuo, objetivo) if a == b)


def _seleccion_torneo(poblacion, aptitudes, k=3):
    candidatos = random.sample(range(len(poblacion)), min(k, len(poblacion)))
    mejor = max(candidatos, key=lambda i: aptitudes[i])
    return poblacion[mejor]


def ejecutar_genetico(mensaje: str, tam_poblacion: int, max_generaciones: int,
                      prob_cruce: float, prob_mutacion: float) -> Dict:
    rng_estado = random.getstate()
    random.seed(SEED)
    try:
        genes = sorted(set(GENES) | set(mensaje))
        n = len(mensaje)
        poblacion = [[random.choice(genes) for _ in range(n)] for _ in range(tam_poblacion)]
        historial: List[int] = []
        mejor, mejor_apt, generaciones = poblacion[0], -1, 0

        for gen in range(1, max_generaciones + 1):
            generaciones = gen
            aptitudes = [_aptitud(ind, mensaje) for ind in poblacion]
            idx = max(range(len(poblacion)), key=lambda i: aptitudes[i])
            mejor, mejor_apt = poblacion[idx][:], aptitudes[idx]
            historial.append(mejor_apt)
            if mejor_apt == n:
                break

            nueva = [mejor[:]]  # elitismo
            while len(nueva) < tam_poblacion:
                p1 = _seleccion_torneo(poblacion, aptitudes)
                p2 = _seleccion_torneo(poblacion, aptitudes)
                if random.random() < prob_cruce and n > 1:
                    corte = random.randint(1, n - 1)
                    h1, h2 = p1[:corte] + p2[corte:], p2[:corte] + p1[corte:]
                else:
                    h1, h2 = p1[:], p2[:]
                for h in (h1, h2):
                    for i in range(n):
                        if random.random() < prob_mutacion:
                            h[i] = random.choice(genes)
                    if len(nueva) < tam_poblacion:
                        nueva.append(h)
            poblacion = nueva

        return {
            "estado": "exitoso",
            "mensaje_oculto_objetivo": mensaje,
            "solucion_obtenida": "".join(mejor),
            "aptitud_alcanzada": mejor_apt,
            "generaciones_ejecutadas": generaciones,
            "convergencia": mejor_apt == n,
            "historial_fitness_max": historial,
        }
    finally:
        random.setstate(rng_estado)


# =====================================================================
# 2) ÁRBOL DE DECISIÓN — riesgo cardiaco
# =====================================================================
FEATURES = ["edad", "presion_sistolica", "colesterol", "frecuencia_max", "angina_ejercicio"]
TARGET = "DiagnosticoCardiopatia"
RUTA_CSV = os.path.join(os.path.dirname(__file__), "data", "dataset_cardiaco_simulado.csv")

# Si las columnas de su CSV se llaman distinto, edítenlas aquí:
#   "nombre_en_el_csv": "nombre_que_usa_la_api"
COLUMN_MAP = {
    "Edad": "edad",
    "PresionSistolica": "presion_sistolica",
    "Colesterol": "colesterol",
    "FrecuenciaMax": "frecuencia_max",
    "AnginaEjercicio": "angina_ejercicio",
}


def _dataset_sintetico(n: int = 1000) -> pd.DataFrame:
    """Respaldo si no existe el CSV de la clase."""
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "edad": rng.integers(18, 90, n),
        "presion_sistolica": rng.integers(90, 200, n),
        "colesterol": rng.integers(120, 420, n),
        "frecuencia_max": rng.integers(70, 210, n),
        "angina_ejercicio": rng.integers(0, 2, n),
    })
    puntaje = (
        (df["edad"] > 50).astype(int) + (df["presion_sistolica"] > 140).astype(int)
        + (df["colesterol"] > 240).astype(int) + (df["frecuencia_max"] < 140).astype(int)
        + 2 * df["angina_ejercicio"]
    )
    ruido = rng.random(n) < 0.05
    df[TARGET] = ((puntaje >= 3) ^ ruido).astype(int)
    return df


def _cargar_dataset() -> Tuple[pd.DataFrame, str]:
    if os.path.exists(RUTA_CSV):
        df = pd.read_csv(RUTA_CSV).rename(columns=COLUMN_MAP)
        if set(FEATURES + [TARGET]).issubset(df.columns):
            return df, "csv"
    return _dataset_sintetico(), "sintetico"


def _entrenar_arbol():
    df, origen = _cargar_dataset()
    clf = DecisionTreeClassifier(criterion="entropy", max_depth=3,
                                 min_samples_leaf=5, random_state=SEED)
    clf.fit(df[FEATURES], df[TARGET])
    return clf, origen


_ARBOL, ORIGEN_DATOS = _entrenar_arbol()


UMBRAL_MEDIO = 0.33
UMBRAL_ALTO = 0.66


def _clasificar_nivel(probabilidad: float) -> str:
    """Convierte la probabilidad de riesgo en un nivel: Bajo, Medio o Alto."""
    if probabilidad < UMBRAL_MEDIO:
        return "Bajo"
    if probabilidad < UMBRAL_ALTO:
        return "Medio"
    return "Alto"


def predecir_riesgo(paciente: Dict) -> Dict:
    fila = pd.DataFrame([[paciente[c] for c in FEATURES]], columns=FEATURES)
    clase = int(_ARBOL.predict(fila)[0])
    prob = float(_ARBOL.predict_proba(fila)[0][list(_ARBOL.classes_).index(1)])
    prob = round(prob, 2)
    nivel = _clasificar_nivel(prob)
    texto = ("Riesgo de Afección Cardiaca Detectado" if clase == 1
             else "Sin Riesgo de Afección Cardiaca Detectado")
    return {
        "estado": "exitoso",
        "paciente_evaluado": paciente,
        "clase_predicha": clase,
        "diagnostico_texto": texto,
        "probabilidad_riesgo": prob,
        "nivel_riesgo": nivel,
    }


# =====================================================================
# 3) K-MEANS — implementación con NumPy (de la práctica no supervisada)
# =====================================================================
def ejecutar_kmeans(datos: List[List[float]], k: int, max_iter: int,
                    tolerancia: float = 1e-4) -> Dict:
    X = np.array(datos, dtype=float)
    rng = np.random.default_rng(SEED)
    centroides = X[rng.choice(X.shape[0], k, replace=False)].copy()
    etiquetas = np.zeros(X.shape[0], dtype=int)

    for _ in range(max_iter):
        distancias = np.linalg.norm(X[:, None, :] - centroides[None, :, :], axis=2)
        etiquetas = np.argmin(distancias, axis=1)
        nuevos = np.zeros_like(centroides)
        for j in range(k):
            puntos = X[etiquetas == j]
            nuevos[j] = puntos.mean(axis=0) if len(puntos) else X[rng.integers(X.shape[0])]
        desplazamiento = np.linalg.norm(nuevos - centroides)
        centroides = nuevos
        if desplazamiento <= tolerancia:
            break

    distancias = np.linalg.norm(X[:, None, :] - centroides[None, :, :], axis=2)
    etiquetas = np.argmin(distancias, axis=1)
    wcss = float(sum(np.sum((X[etiquetas == j] - centroides[j]) ** 2) for j in range(k)))

    return {
        "estado": "exitoso",
        "k_utilizado": k,
        "num_muestras": int(X.shape[0]),
        "centroides_finales": np.round(centroides, 2).tolist(),
        "etiquetas_asignadas": etiquetas.tolist(),
        "inercia_wcss": round(wcss, 2),
    }
