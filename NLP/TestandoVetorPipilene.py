from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
import pandas as pd

df = pd.read_csv('dataset_avaliacoes.csv')
df = df.dropna()

x = df['avaliacao']
y = df['sentimento']

x_treino, x_test, y_treino, y_test = train_test_split(x, y, test_size=0.2,
                                                      random_state=42,
                                                      stratify=y)

modelo = Pipeline([
    ('vetorizar', CountVectorizer(max_features=500)),
    ('classficador', LogisticRegression(random_state=42)),
])

modelo.fit(x_treino, y_treino)
previsoes = modelo.predict(x_test)
print(f'Accuraccy: {accuracy_score(y_test, previsoes)}')
print(f'Matriz confusion: {confusion_matrix(y_test, previsoes)}')
print(f'Classificacao: \n{classification_report(y_test, previsoes)}')
