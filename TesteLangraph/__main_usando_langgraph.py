import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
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
        return f'O preço do {produto} é R${precos[produto]:.2f}.'
    return f'O produto "{produto}" não foi encontrado.'


@tool
def consultar_preco_mais_alto() -> str:
    """Consulta qual o produto mais caro do inventario, retornando o preço e o nome."""
    precos_inventario = {
        'monitor': 1400.00,
        'mouse gamer': 356.90,
        'fone de ouvido gamer': 230.00,
        'impressora': 999.00,
    }
    nome_preco_mais_alto = max(precos_inventario, key=precos_inventario.get)
    preco_mais_alto = precos_inventario[nome_preco_mais_alto]
    return f'O produto mais caro é {nome_preco_mais_alto} custando R${preco_mais_alto:.2f}'


ferramentas = [consultar_estoque, consultar_preco_produto, consultar_preco_mais_alto]


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


class Agent:
    def __init__(self, system=''):
        self.system = system
        self.messages = []
        if self.system:
            # Usa SystemMessage nativo do LangChain
            self.messages.append(SystemMessage(content=self.system))


        self.model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)
        self.modelo_com_ferramentas = self.model.bind_tools(ferramentas)
        self.app = self.construir_grafo()

    def construir_grafo(self):
        workflow = StateGraph(AgentState)

        def chamar_modelo(state: AgentState):
            response = self.modelo_com_ferramentas.invoke(state["messages"])
            return {"messages": [response]}

        workflow.add_node("chatbot", chamar_modelo)
        workflow.add_node("tools", ToolNode(ferramentas))

        workflow.set_entry_point("chatbot")

        workflow.add_conditional_edges(
            "chatbot",
            lambda state: "tools" if state["messages"][-1].tool_calls else END
        )

        workflow.add_edge("tools", "chatbot")

        return workflow.compile()

    def __call__(self, message):
        # Usa HumanMessage nativo do LangChain
        self.messages.append(HumanMessage(content=message))

        resultado = self.app.invoke({"messages": self.messages})

        # Atualiza a memória de mensagens completa retornada pelo grafo
        self.messages = resultado['messages']
        return self.messages[-1].content


if __name__ == '__main__':
    agent = Agent(system='''Você é um assistente útil e objetivo para uma empresa de eletrónicos.
    Utilize as ferramentas disponíveis sempre que precisar de consultar preços, produtos mais caros ou quantidades em estoque.
    Se o utilizador pedir informações sobre múltiplos itens, você pode chamar as ferramentas necessárias de uma só vez.''')

    print(agent('Qual o preço do monitor e do mouse gamer?'))
    print(agent('Qual é o produto mais caro do estoque?'))
