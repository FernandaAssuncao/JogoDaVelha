from sklearn.feature_extraction.text import TfidfVectorizer

textos = [
    "produto excelente excelente",
    "produto quebrado",
    "produto muito bom"
]

vetorizador = TfidfVectorizer()
matriz = vetorizador.fit_transform(textos)

print(vetorizador.get_feature_names_out())
print(matriz.toarray().round(2))
