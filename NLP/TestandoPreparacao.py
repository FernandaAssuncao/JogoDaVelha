
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Baixar recursos do NLTK
nltk.download("stopwords")
nltk.download("rslp")

# 2. Preparar ferramentas do NLTK
stop_words = set(stopwords.words("portuguese"))

# Preservar palavras importantes para negação
stop_words -= {"não", "nunca", "nem", "jamais", "sem"}

stemmer = RSLPStemmer()

# 3. Criar função de pré-processamento
def preprocessar(texto):
    tokens = nltk.wordpunct_tokenize(texto.lower())

    tokens_filtrados = [
        palavra
        for palavra in tokens
        if palavra.isalpha() and palavra not in stop_words
    ]

    palavras_reduzidas = [
        stemmer.stem(palavra)
        for palavra in tokens_filtrados
    ]

    return " ".join(palavras_reduzidas)


# 4. Carregar os dados
df = pd.read_csv("dataset_avaliacoes.csv")

df = df.dropna(subset=["avaliacao", "sentimento"])

# 5. Separar textos e sentimentos
X = df["avaliacao"].astype(str)
y = df["sentimento"]

# 6. Separar treino e teste ANTES de aprender o vocabulário
x_treino, x_test, y_treino, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Criar o pipeline
modelo = Pipeline([
    ("vetorizador", CountVectorizer(
        preprocessor=preprocessar,
        max_features=500
    )),
    ("classificador", LogisticRegression(max_iter=1000))
])

# 8. Treinar
modelo.fit(x_treino, y_treino)

# 9. Prever
previsoes = modelo.predict(x_test)

# 10. Avaliar
print("Accuracy:", accuracy_score(y_test, previsoes))
print("Matriz de confusão:")
print(confusion_matrix(y_test, previsoes))
print("Relatório:")
print(classification_report(y_test, previsoes))

# 11. Verificar as palavras mais frequentes no treino
vetorizador = modelo.named_steps["vetorizador"]

matriz_treino = vetorizador.transform(x_treino)

frequencia_total = matriz_treino.sum(axis=0)

frequencias = pd.DataFrame({
    "palavra": vetorizador.get_feature_names_out(),
    "frequencia": frequencia_total.A1
})

print(frequencias.sort_values(
    by="frequencia",
    ascending=False
).head(20))
