import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langgraph.checkpoint.sqlite import SqliteSaver

import sqlite3

load_dotenv()


# ==========================================
# 1. FERRAMENTAS DO AGENTE (Search + Scrape)
# ==========================================

@tool
def buscar_na_web(query: str) -> str:
    """Realiza uma busca na web e retorna os títulos, resumos e URLs dos principais resultados."""
    # Exemplo simples usando a API da Tavily (ótima para agentes)
    # Requer TAVILY_API_KEY no seu arquivo .env
    from langchain_community.tools.tavily_search import TavilySearchResults

    search = TavilySearchResults(max_results=3)
    return search.invoke({"query": query})


@tool
def raspar_pagina_web(url: str) -> str:
    """Faz o web scraping do conteúdo textual de uma URL específica."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(url, headers=headers, timeout=10)

        if response.status_code != 200:
            return f"Falha ao acessar a página. Código de status: {response.status_code}"

        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove elementos desnecessários do HTML
        for script_or_style in soup(["script", "style", "header", "footer", "nav"]):
            script_or_style.decompose()

        # Extrai o texto limpo
        texto = soup.get_text(separator=' ')
        linhas = (line.strip() for line in texto.splitlines())
        texto_limpo = '\n'.join(chunk for chunk in linhas if chunk)

        # Limita o tamanho do texto para não estourar o limite de tokens do LLM
        return texto_limpo[:4000]

    except Exception as e:
        return f"Erro ao fazer scraping da URL: {str(e)}"


# Lista com as ferramentas que o agente pode usar
ferramentas = [buscar_na_web, raspar_pagina_web]


# ==========================================
# 2. ESTRUTURA DO AGENTE
# ==========================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


class AgenteWeb:
    def __init__(self):
        # Modelo recomendado da Groq com bom suporte a ferramentas
        api_key = api_key = os.getenv('GROQ_API_KEY')
        self.model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)
        self.modelo_com_ferramentas = self.model.bind_tools(ferramentas)

        self.conn = sqlite3.connect('baseTeste.db', check_same_thread=False)

        # 2. Inicializa o checkpointer com a conexão aberta
        self.checkpointer = SqliteSaver(self.conn)

        # 3. Garante que as tabelas de memória existem no banco de dados
        self.checkpointer.setup()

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

        return workflow.compile(checkpointer=self.checkpointer,
                                interrupt_before=["tools"])

    def executar(self, pergunta: str, thread_id:str = 'sessao_default'):
        config = {"configurable": {"thread_id": thread_id}}

        prompt_sistema = SystemMessage(content="""
        Você é um pesquisador autônomo especialista em busca na web e extração de dados.
        Sua missão é responder à dúvida do usuário buscando informações atualizadas na internet.

        Fluxo recomendado:
        1. Use `buscar_na_web` para encontrar páginas relevantes sobre o assunto.
        2. Se precisar de mais detalhes de algum link retornado na busca, use `raspar_pagina_web` com a URL do site.
        3. Analise o conteúdo extraído e responda de forma clara, objetiva e citando as fontes quando relevante.
        """)

        mensagens = [prompt_sistema, HumanMessage(content=pergunta)]
        self.app.invoke({"messages": mensagens}, config=config)
        while True:
            estado_atual = self.app.get_state(config)
            if not estado_atual.next:
                break
            ultima_mensagem = estado_atual.values["messages"][-1]

            print("\n" + "=" * 50)
            print("Pausa de Aprovacão Humana (HITL)")
            print("O agente quer executar a(s) seguinte(s) ferramenta(s):")

            for call in ultima_mensagem.tool_calls:
                print(f" -> Ferramenta: {call['name']}")
                print(f" -> Argumentos: {call['args']}")
            print("=" * 50)
            decisao = input("Deseja autorizar a execução? (s/n): ").strip().lower()

            if decisao == 's':
                print("\n[INFO] Ação APROVADA pelo humano. Continuando execução...")
                # Passa None para continuar exatamente do nó onde foi interrompido ('tools')
                self.app.invoke(None, config=config)
            else:
                print("\n[INFO] Ação REJEITADA pelo humano. Encerrando fluxo...")
                return "A execução foi cancelada pelo operador humano."

        estado_final = self.app.get_state(config)
        return estado_final.values["messages"][-1].content


# ==========================================
# 3. EXECUÇÃO
# ==========================================

if __name__ == '__main__':
    agente = AgenteWeb()

    pergunta = "Quais coisas eu já te perguntei?"
    print(f"Pergunta: {pergunta}\n")

    resposta = agente.executar(pergunta, thread_id='usuario_1')
    print("--- Resposta do Agente ---")
    print(resposta)
