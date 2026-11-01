from typing import TypedDict

from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()
api_key = os.getenv('API_KEY')

@tool
def consultar_estoque(item: str) -> str:
    """Consulta a quantidade de um item específico no estoque da empresa."""
    item = item.lower()
    estoque = {
        'monitor': 75,
        'mouse gamer': 120,
        'fone de ouvido gamer': 12,
        'impressora': 540,
    }
    if item in estoque:
        return f'Temos {estoque[item]} {item} em estoque.'
    else:
        return f'Item "{item}" não encontrado.'

@tool
def consultar_preco_produto(produto: str) -> str:
    """Consulta o preço de um produto específico no catálogo."""
    produto = produto.lower()
    precos = {
        'monitor': 1400.00,
        'mouse gamer': 356.90,
        'fone de ouvido gamer': 230.00,
        'impressora': 999.00,
    }
    if produto in precos:
        return f'O preço do {produto} é R${precos[produto]}.'
    else:
        return f'O produto "{produto}" não foi encontrado.'

@tool
def consultar_preco_mais_alto() -> str:
    """Consulta qual o produto mais caro do inventario, retornando o preço e o nome"""
    precos_inventario = {
        'monitor': 1400.00,
        'mouse gamer': 356.90,
        'fone de ouvido gamer': 230.00,
        'impressora': 999.00,
    }
    nome_preco_mais_alto = max(precos_inventario, key=precos_inventario.get)
    preco_mais_alto = precos_inventario[nome_preco_mais_alto]
    return f'O produto mais caro é {nome_preco_mais_alto} custando R${preco_mais_alto}'

ferramentas = [consultar_estoque, consultar_preco_produto, consultar_preco_mais_alto]

class Agent:
    def __init__(self, system=''):
        self.system = system
        self.messages = []
        if self.system:
            self.messages.append({'role': 'system', 'content': self.system})
        self.model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)
        self.modelo_com_ferramentas = self.model.bind_tools(ferramentas)

    def __call__(self, message):
        self.messages.append({'role': 'user', 'content': message})
        result = self.execute()
        self.messages.append({'role': 'assistant', 'content': result})
        return result

    def execute(self):
        prompt = ''
        for msg in self.messages:
            prompt += f'{msg["role"]}: {msg["content"]}\n'
        response = self.modelo_com_ferramentas.invoke(prompt)
        if response.tool_calls:
            print('O modelo decidiu usar uma função')
            for acao in response.tool_calls:
                nome_funcao = acao['name']
                argurmentos = acao['args']
                print(f'Acão escolhida pela IA: {nome_funcao}')
                print(f'Argumentos: {argurmentos}')

                if nome_funcao == 'consultar_estoque':
                    resultado = consultar_estoque.invoke(argurmentos)
                    return resultado
                elif nome_funcao == 'consultar_preco_produto':
                    resultado = consultar_preco_produto.invoke(argurmentos)
                    return resultado
                elif nome_funcao == 'consultar_preco_mais_alto':
                    resultado = consultar_preco_mais_alto.invoke(argurmentos)
                    return resultado

        return response.text

class AgentState(TypedDict):
    pergunta: str
    historico: list[str]
    acao_pendente: str
    resposta_final: str

if __name__ == '__main__':
    agent = Agent(system='''Você é um assistente util e objetivo, 
    sobre um estoque de uma empresa de venda de aparelhos eletronico.
    Voce pode utilizar duas funções consultar_historico com o parametro do item desejado
     e consultar_preco com o produto desejado consultar_preco_mais_alto. Exempo:
     Usuario: Quantos mouses tem no historico.
     Voce: preciso executar a função consultar_estoque com o parametro item=mouse.
     Sistema executa e te retorna a resposta para voce continuar respondendo o usuario.''')
    print(agent('Qual o preço do monitor?'))
    print(agent('Qual é o produto mais caro do estoque?'))
