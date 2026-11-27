# API RESTful de Inteligencia Artificial con FastAPI

Proyecto final de **Fundamentos de Inteligencia Artificial** — División de Tecnologías de la Información, UTP.

**Integrantes:** _(nombre 1)_, _(nombre 2)_, _(nombre 3)_

## Descripción técnica

Backend en Python (FastAPI) con tres endpoints `POST` que exponen algoritmos de IA vistos en el curso:

| Endpoint | Algoritmo | Descripción |
|---|---|---|
| `POST /genetico` | Algoritmo Genético | Reconstruye un mensaje oculto (selección por torneo, cruce de un punto, mutación y elitismo). |
| `POST /arbol_decision` | Árbol de Decisión (supervisado) | Predice riesgo de afección cardiaca (entropía, `max_depth=3`, `min_samples_leaf=5`). |
| `POST /cluster` | K-Means (no supervisado) | Agrupa una matriz de puntos y devuelve centroides, etiquetas e inercia WCSS. |

### Arquitectura

```
proyecto_final_ia/
├── main.py          # Punto de acceso único: FastAPI y los 3 endpoints
├── models.py        # Esquemas Pydantic (Request / Response)
├── services.py      # Lógica de negocio (AG, Árbol, K-Means)
├── requirements.txt
├── data/            # (opcional) dataset_cardiaco_simulado.csv
└── README.md
```

La validación de entrada se hace con Pydantic (`Field`, `ge`, `gt`, `le`); los datos inválidos devuelven **HTTP 422**.
Todas las respuestas son JSON.

> **Datos del árbol:** el modelo se entrena al iniciar con `data/dataset_cardiaco_simulado.csv` (300 pacientes).

## Instalación

```bash
git clone <URL_DEL_REPOSITORIO>
cd proyecto_final_ia
python -m venv .venv
# Windows: .venv\Scripts\activate    |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
uvicorn main:app --reload --port 8000
```

Swagger UI: <http://localhost:8000/docs>

## Ejemplos de uso (cURL)

### POST /genetico
```bash
curl -X POST http://localhost:8000/genetico -H "Content-Type: application/json" -d '{
  "mensaje_oculto": "IA EVOLUTIVA 2026",
  "tam_poblacion": 200,
  "max_generaciones": 500,
  "prob_cruce": 0.8,
  "prob_mutacion": 0.05
}'
```

### POST /arbol_decision
```bash
curl -X POST http://localhost:8000/arbol_decision -H "Content-Type: application/json" -d '{
  "edad": 55,
  "presion_sistolica": 145,
  "colesterol": 240,
  "frecuencia_max": 130,
  "angina_ejercicio": 1
}'
```

### POST /cluster
```bash
curl -X POST http://localhost:8000/cluster -H "Content-Type: application/json" -d '{
  "k_clusters": 2,
  "max_iteraciones": 100,
  "datos": [[25, 60], [27, 58], [80, 15], [82, 17], [26, 61]]
}'
```

### Ejemplo de error de validación (HTTP 422)
```bash
curl -X POST http://localhost:8000/genetico -H "Content-Type: application/json" -d '{
  "mensaje_oculto": "hola", "tam_poblacion": 5, "max_generaciones": 100,
  "prob_cruce": 0.8, "prob_mutacion": 0.05
}'
```

## Distribución del trabajo

| Integrante | Responsabilidad |
|---|---|
| _(nombre 1)_ | Repositorio, `main.py`, integración y pruebas en Swagger |
| _(nombre 2)_ | `models.py`, endpoint y lógica del Algoritmo Genético |
| _(nombre 3)_ | Árbol de Decisión, K-Means y `README.md` |
