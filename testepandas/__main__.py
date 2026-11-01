import pandas as pd
import numpy as np

df = pd.read_csv('credit_risk_dataset.csv')

colunas_selecionadas = [
    'person_age',
    'person_income',
    'loan_amnt',
    'loan_percent_income',
    'cb_person_default_on_file',
    'loan_status'
]

df = df[colunas_selecionadas]
df = df.dropna()

print(df.info())
print(df.head())
print(list(df.columns))
