import os
import sqlite3
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


# ==========================================
# 1. FERRAMENTAS DO AGENTE
# ==========================================

@tool
def buscar_na_web(query: str) -> str:
    """Realiza uma busca na web e retorna os principais resultados."""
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
            return f"Falha ao acessar. Código: {response.status_code}"

        soup = BeautifulSoup(response.text, 'html.parser')
        for s in soup(["script", "style", "header", "footer", "nav"]):
            s.decompose()

        texto = soup.get_text(separator=' ')
        linhas = (line.strip() for line in texto.splitlines())
        return '\n'.join(chunk for chunk in linhas if chunk)[:4000]

    except Exception as e:
        return f"Erro ao fazer scraping: {str(e)}"


ferramentas_pesquisador = [buscar_na_web, raspar_pagina_web]


# ==========================================
# 2. ESTADO MULTI-AGENTE
# ==========================================

class MultiAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    next: str  # Armazena qual o próximo agente a ser chamado pelo Supervisor


# ==========================================
# 3. ESTRUTURA DO SISTEMA MULTI-AGENTES
# ==========================================

class AgenteWebMulti:
    def __init__(self):
        api_key = os.getenv('GROQ_API_KEY')
        self.llm = ChatGroq(model='openai/gpt-oss-120b', api_key=api_key)

        # Banco de Dados
        self.conn = sqlite3.connect('baseTesteMulti.db', check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)
        self.checkpointer.setup()

        self.app = self.construir_grafo()

    def construir_grafo(self):
        workflow = StateGraph(MultiAgentState)

        # --- NÓ 1: SUPERVISOR (Decide quem trabalha) ---
        def no_supervisor(state: MultiAgentState):
            prompt = SystemMessage(content="""
                Você é o Supervisor de uma equipe composta por:
                1. 'pesquisador': Especialista em buscar e extrair dados da web.
                2. 'redator': Especialista em compilar dados e gerar textos claros e amigáveis.

                Analise as mensagens e escolha quem deve agir agora:
                - Se o usuário perguntar algo que exige busca na internet, escolha 'pesquisador'.
                - Se houver dados ou se a pergunta for simples/direta e você só precisa responder ou formatar, escolha 'redator'.
                - Se a resposta do redator já respondeu à dúvida ou a conversa acabou, responda 'FINISH'.

                Responda APENAS com uma dessas opções em texto puro: 'pesquisador', 'redator' ou 'FINISH'.
                """)

            # Passamos tool_choice="none" explicitamente para a Groq não tentar chamar ferramentas no nó do supervisor
            llm_sem_tools = self.llm.bind(tool_choice="none")
            res = llm_sem_tools.invoke([prompt] + state["messages"])
            decisao = res.content.strip().lower()

            if 'pesquisador' in decisao:
                proximo = 'pesquisador'
            elif 'redator' in decisao:
                proximo = 'redator'
            else:
                proximo = 'FINISH'

            return {"next": proximo}

        # --- NÓ 2: PESQUISADOR (Possui acesso a ferramentas) ---
        llm_pesquisador = self.llm.bind_tools(ferramentas_pesquisador)

        def no_pesquisador(state: MultiAgentState):
            prompt = SystemMessage(content="""
            Você é o Pesquisador. Sua missão é buscar dados na internet usando as ferramentas disponíveis.
            Retorne apenas os fatos brutos encontrados.
            """)
            res = llm_pesquisador.invoke([prompt] + state["messages"])
            return {"messages": [res]}

        # --- NÓ 3: REDATOR (Apenas formata o texto) ---
        def no_redator(state: MultiAgentState):
            prompt = SystemMessage(content="""
            Você é o Redator. Sua função é ler o histórico, compilar as informações trazidas pelo pesquisador
            e responder ao usuário de forma amigável, clara e bem estruturada.
            """)
            res = self.llm.invoke([prompt] + state["messages"])
            return {"messages": [res]}

        # --- REGISTRO DOS NÓS NO GRAFO ---
        workflow.add_node("supervisor", no_supervisor)
        workflow.add_node("pesquisador", no_pesquisador)
        workflow.add_node("tools_pesquisador", ToolNode(ferramentas_pesquisador))
        workflow.add_node("redator", no_redator)

        # --- DEFINIÇÃO DO FLUXO (ROTEAMENTO) ---
        workflow.set_entry_point("supervisor")

        # Supervisor redireciona de acordo com o resultado da sua decisão
        workflow.add_conditional_edges(
            "supervisor",
            lambda state: state["next"],
            {
                "pesquisador": "pesquisador",
                "redator": "redator",
                "FINISH": END
            }
        )

        # Pesquisador decide se vai usar ferramentas ou devolver pro supervisor
        workflow.add_conditional_edges(
            "pesquisador",
            lambda state: "tools_pesquisador" if state["messages"][-1].tool_calls else "supervisor"
        )
        workflow.add_edge("tools_pesquisador", "pesquisador")

        # Redator sempre devolve para o supervisor finalizar
        workflow.add_edge("redator", "supervisor")

        # Compila garantindo HITL no nó de ferramentas do Pesquisador
        return workflow.compile(
            checkpointer=self.checkpointer,
            interrupt_before=["tools_pesquisador"]
        )

    def executar(self, pergunta: str, thread_id: str = 'sessao_default'):
        config = {"configurable": {"thread_id": thread_id}}
        mensagens = [HumanMessage(content=pergunta)]

        # Envia a mensagem do usuário para o fluxo
        self.app.invoke({"messages": mensagens}, config=config)

        # Loop HITL
        while True:
            estado_atual = self.app.get_state(config)

            if not estado_atual.next:
                break

            # Se o próximo nó for a execução das ferramentas do pesquisador
            if "tools_pesquisador" in estado_atual.next:
                ultima_mensagem = estado_atual.values["messages"][-1]

                print("\n" + "=" * 50)
                print("Pausa de Aprovação Humana (HITL)")
                print("O agente PESQUISADOR quer executar:")

                for call in ultima_mensagem.tool_calls:
                    print(f" -> Ferramenta: {call['name']}")
                    print(f" -> Argumentos: {call['args']}")
                print("=" * 50)

                decisao = input("Deseja autorizar a execução? (s/n): ").strip().lower()

                if decisao == 's':
                    print("\n[INFO] Ação APROVADA. Executando ferramenta...")
                    self.app.invoke(None, config=config)
                else:
                    print("\n[INFO] Ação REJEITADA pelo humano. Encerrando...")
                    return "Execução cancelada pelo operador humano."
            else:
                # Nós normais (supervisor/redator) rodam automaticamente
                self.app.invoke(None, config=config)

        estado_final = self.app.get_state(config)
        return estado_final.values["messages"][-1].content


# ==========================================
# 4. EXECUÇÃO
# ==========================================

if __name__ == '__main__':
    agente = AgenteWebMulti()

    pergunta = "Qual o ultimo lançamento do gimini?"
    print(f"Pergunta: {pergunta}\n")

    resposta = agente.executar(pergunta, thread_id='usuario_2')
    print("\n--- Resposta Final ---")
    print(resposta)
