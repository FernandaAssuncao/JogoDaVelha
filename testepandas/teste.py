import pandas as pd
import os

if not os.path.exists('Testes.csv'):
    df = pd.DataFrame(columns=['idade', 'nome'])
    df.to_csv('Testes.csv', index=False)

# nova_linha = {'idade': 19, 'nome': 'Heitor Cortês Ferraz'}
# df = pd.read_csv('Testes.csv')
# df = pd.concat([df, pd.DataFrame([nova_linha])], ignore_index=True)
# df.to_csv('Testes.csv', index=False)
df = pd.read_csv('Testes.csv')
dados = df.to_dict(orient='records')

for pessoa in dados:
    print(f'Nome: {pessoa["nome"]} idade: {pessoa["idade"]}')
print(df['idade'].max())
