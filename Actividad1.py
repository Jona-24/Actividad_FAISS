# %%
from sentence_transformers import SentenceTransformer

# %%
model = SentenceTransformer('all-MiniLM-L6-v2')

# %%
#Busqueda
consulta = "¿Que recuerda a la infancia"
#Creacion de lista de frases
frases = [
    "El amanecer en la montaña revela colores que no existen en la ciudad.",
    "Los algoritmos cuánticos prometen cambiar la forma en que resolvemos problemas complejos.",
    "Un perro corre feliz por la playa mientras las olas rompen suavemente.",
    "La historia del arte está llena de secretos que aún no hemos descubierto.",
    "El café colombiano tiene un aroma que despierta recuerdos de infancia."
]

# %%
#Generacion de embeddings
embeddings = model.encode(frases)

#Conversion a float 32 para reducir el tamaño de los embeddings
embeddings = embeddings.astype('float32')

# %%
#Inicializacion de indices de FAISS plano IndexFlatL2
import faiss
dimension = embeddings.shape[1]  # Dimensión de los embeddings
index = faiss.IndexFlatL2(dimension)

#Añadir los vectores de frases al índice
index.add(embeddings)

# %%
#Conversion de la consulta en lenguaje natural a vector de embedding
def buscar_frase(consulta, top_k=1):
    consulta_embedding = model.encode([consulta]).astype('float32')
    D, I = index.search(consulta_embedding, top_k)
    return I[0], D[0]


# %%
#Ejemplo de consulta

indices, distancias = buscar_frase(consulta)
print("Consulta:", consulta)
print("Frases más similares:")
for idx, distancia in zip(indices, distancias):
    print(f"Frase: {frases[idx]}, Distancia: {distancia}")



