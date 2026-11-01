from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd

df = pd.read_csv('dataset_avaliacoes.csv')
df = df.dropna()
print(df)
vetorizar = CountVectorizer(max_features=500)

bags = vetorizar.fit_transform(df.avaliacao)

matriz = pd.DataFrame.sparse.from_spmatrix(bags, columns=vetorizar.get_feature_names_out())

x_treino, x_test, y_treino, y_test = train_test_split(bags, df.sentimento,
                                                      test_size=0.2,
                                                      random_state=42)

logistic = LogisticRegression()
logistic.fit(x_treino, y_treino)
previsoes = logistic.predict(x_test)
print(f'Accuraccy: {accuracy_score(y_test, previsoes)}')
print(f'Matriz confusion: {confusion_matrix(y_test, previsoes)}')
print(f'Classificacao: \n{classification_report(y_test, previsoes)}')

# Soma as colunas para obter a contagem total de cada palavra
frequencia_total = matriz.sum(axis=0)

# Ordena da mais frequente para a menos frequente e mostra as 10 primeiras
print(frequencia_total.sort_values(ascending=False).head(20))
