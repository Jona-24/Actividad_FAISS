# Búsqueda Semántica con Sentence Transformers y FAISS

## Descripción

Este proyecto implementa un sistema de búsqueda semántica en lenguaje natural utilizando **Sentence Transformers** y **FAISS** (Facebook AI Similarity Search). El sistema convierte frases en vectores de embedding y busca aquellas más similares a una consulta dada, sin necesidad de coincidencia exacta de palabras.

## Características

-  Búsqueda semántica en lenguaje natural
-  Utiliza el modelo `all-MiniLM-L6-v2` de Sentence Transformers
-  Indexación eficiente con FAISS
-  Embeddings optimizados en float32
-  Búsqueda configurable (top-k resultados)

## Requisitos del Sistema

- Python 3.12.10
- Windows/Linux/MacOS

## Instalación

### 1. Activar el entorno virtual

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

## Uso

### Ejecución en Python

```bash
python Actividad1.py
```

### Ejecución en Jupyter Notebook

```bash
jupyter notebook Actividad1.ipynb
```

## Ejemplo de Uso

```python
from sentence_transformers import SentenceTransformer

# Cargar modelo de embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Lista de frases para buscar y consulta a realizar
consulta = "¿que aroma recuerda la infancia?"

frases = [
    "El amanecer en la montaña revela colores que no existen en la ciudad.",
    "Los algoritmos cuánticos prometen cambiar la forma en que resolvemos problemas complejos.",
    "Un perro corre feliz por la playa mientras las olas rompen suavemente.",
    "La historia del arte está llena de secretos que aún no hemos descubierto.",
    "El café colombiano tiene un aroma que despierta recuerdos de infancia."
]

# Generar embeddings
embeddings = model.encode(frases).astype('float32')

# Función de búsqueda
def buscar_frase(consulta, top_k=1):
    consulta_embedding = model.encode([consulta]).astype('float32')
    D, I = index.search(consulta_embedding, top_k)
    return I[0], D[0]

# Ejemplo
indices, distancias = buscar_frase(consulta)
```

## Dependencias Principales

| Paquete | Versión | Descripción |
|---------|---------|-------------|
| **sentence-transformers** | - | Modelos de embeddings de texto |
| **faiss-cpu** | 1.13.2 | Búsqueda eficiente de similitud |
| **numpy** | 2.4.4 | Operaciones numéricas |

```
Actividad 1/
├── Actividad1.py           # Script principal en Python
├── Actividad1.ipynb        # Notebook interactivo
├── requirements.txt        # Dependencias del proyecto
├── Readme                  # Este archivo


## Cómo Funciona

1. **Carga del Modelo**: Se carga el modelo `all-MiniLM-L6-v2` que puede generar embeddings de 384 dimensiones
2. **Generación de Embeddings**: Se convierten todas las frases a vectores numéricos
3. **Indexación con FAISS**: Los vectores se almacenan en un índice `IndexFlatL2` para búsqueda eficiente
4. **Búsqueda Semántica**: Se convierte la consulta en embedding y se buscan los vectores más similares usando distancia euclidiana (L2)

## Resultados

El script busca la frase más similar a la consulta **"¿Que recuerda a la infancia"** y devuelve:
- El índice de la frase más similar
- La distancia euclidiana (menor = más similar)

## Notas

- La distancia L2 mide la similitud semántica entre embeddings (valores menores indican mayor similitud)
- Es posible aumentar `top_k` para obtener múltiples resultados similares
- El modelo es ligero (384 dimensiones) ideal para aplicaciones prácticas

## Autor

Actividad 1 - Integración y operativización de modelos IA
Jonathan Tautiva Cely
