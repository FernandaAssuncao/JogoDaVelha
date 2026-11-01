import os
import requests
import sqlite3
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from typing import TypedDict, Annotated

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


# ==========================================
# 1. FERRAMENTAS COMPARTILHADAS (WEB)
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
            return f"Falha ao acessar a página. Código de status: {response.status_code}"
        soup = BeautifulSoup(response.text, 'html.parser')
        for script_or_style in soup(["script", "style", "header", "footer", "nav"]):
            script_or_style.decompose()
        texto = soup.get_text(separator=' ')
        linhas = (line.strip() for line in texto.splitlines())
        texto_limpo = '\n'.join(chunk for chunk in linhas if chunk)
        return texto_limpo[:4000]
    except Exception as e:
        return f"Erro ao fazer scraping da URL: {str(e)}"


ferramentas_web = [buscar_na_web, raspar_pagina_web]


# ==========================================
# 2. ESTADO DOS AGENTES
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ==========================================
# 3. CLASSE DO AGENTE PESQUISADOR (ESPECIALISTA)
# ==========================================
class AgentePesquisadorWeb:
    def __init__(self, api_key: str):
        # Cada classe gerencia seu próprio modelo e dependências
        self.model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)
        self.model_com_ferramentas = self.model.bind_tools(ferramentas_web)
        self.graph = self._construir_grafo()

    def _chamar_modelo_pesquisa(self, state: AgentState):
        """Nó interno com compressão de histórico para evitar estouro de TPM."""

        # 🟢 CORREÇÃO: Pegamos apenas as últimas 4 mensagens do histórico
        # Isso impede que raspagens antigas fiquem acumulando infinitamente na chamada da API
        mensagens_recentes = state["messages"][-4:]

        mensagens_envio = [
                              SystemMessage(content="""Você é o Agente Pesquisador. 
                    Analise os dados extraídos das ferramentas da web de forma ultra-resumida. 
                    Evite textos longos para não estourar o limite de tokens.""")
                          ] + mensagens_recentes

        response = self.model_com_ferramentas.invoke(mensagens_envio)
        return {"messages": [response]}

    def _construir_grafo(self):
        """Monta o subgrafo interno do pesquisador."""
        sub_workflow = StateGraph(AgentState)

        # Define os nós usando os métodos internos da própria classe
        sub_workflow.add_node("pesquisador_core", self._chamar_modelo_pesquisa)
        sub_workflow.add_node("ferramentas_web", ToolNode(ferramentas_web))

        sub_workflow.set_entry_point("pesquisador_core")

        sub_workflow.add_conditional_edges(
            "pesquisador_core",
            lambda state: "ferramentas_web" if state["messages"][-1].tool_calls else END
        )
        sub_workflow.add_edge("ferramentas_web", "pesquisador_core")

        # Retorna o grafo compilado pronto para ser usado por fora
        return sub_workflow.compile()


# ==========================================
# 4. CLASSE DO AGENTE SUPERVISOR (ORQUESTRADOR)
# ==========================================
class AgenteSupervisorGeral:
    def __init__(self, api_key: str, subgrafo_pesquisador):
        self.model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)

        # Recebe o subgrafo instanciado da outra classe
        self.subgrafo_pesquisador = subgrafo_pesquisador

        # Configuração de banco de dados para a memória persistente
        self.conn = sqlite3.connect('baseTesteIA.db', check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)
        self.checkpointer.setup()

        self.app = self._construir_super_grafo()

    def _chamar_supervisor(self, state: AgentState):
        """Nó interno da classe do Supervisor."""
        response = self.model.invoke(state["messages"])
        return {"messages": [response]}

    def _rotear_supervisor(self, state: AgentState):
        """Borda condicional para decidir o próximo passo do fluxo."""
        ultima_msg = state["messages"][-1].content.lower()
        if "[chamar_pesquisador]" in ultima_msg:
            return "nó_agente_pesquisador"
        return END

    def _construir_super_grafo(self):
        """Monta o grafo principal acoplando as classes externas."""
        workflow = StateGraph(AgentState)

        # Nós do Supervisor
        workflow.add_node("supervisor_core", self._chamar_supervisor)

        # 🔥 A MÁGICA: Adiciona o grafo da outra classe diretamente como um nó!
        workflow.add_node("nó_agente_pesquisador", self.subgrafo_pesquisador)

        workflow.set_entry_point("supervisor_core")

        # Configura as transições entre os nós da classe e a classe externa
        workflow.add_conditional_edges("supervisor_core", self._rotear_supervisor)
        workflow.add_edge("nó_agente_pesquisador", "supervisor_core")

        # Mantém sua pausa HITL antes de transferir o controle para a outra classe
        return workflow.compile(checkpointer=self.checkpointer, interrupt_before=["nó_agente_pesquisador"])

    def executar(self, pergunta: str, thread_id: str = 'sessao_classes_separadas'):
        config = {"configurable": {"thread_id": thread_id}}

        estado_atual = self.app.get_state(config)
        if estado_atual.values and estado_atual.values.get("messages"):
            mensagens = [HumanMessage(content=pergunta)]
        else:
            prompt_sistema = SystemMessage(content="""
            Você é o Agente Supervisor. Sua missão é conversar com o usuário.
            - Se precisar de dados da internet, responda EXATAMENTE com o gatilho: [CHAMAR_PESQUISADOR] seguido do termo de busca.
            """)
            mensagens = [prompt_sistema, HumanMessage(content=pergunta)]

        self.app.invoke({"messages": mensagens}, config=config)

        while True:
            estado_atual = self.app.get_state(config)
            if not estado_atual.next:
                break

            print("\n" + "=" * 50)
            print("Pausa de Aprovação Humana (HITL) - Transferência entre Classes")
            print(f"O Supervisor quer ativar a classe 'AgentePesquisadorWeb'!")
            print("=" * 50)

            decisao = input("Deseja autorizar a ativação? (s/n): ").strip().lower()
            if decisao == 's':
                print("\n[INFO] Autorizado. Mudando contexto de classe...")
                self.app.invoke(None, config=config)
            else:
                print("\n[INFO] Rejeitado. Encerrando fluxo...")
                return "A execução foi interrompida pelo operador."

        estado_final = self.app.get_state(config)
        return estado_final.values["messages"][-1].content


# ==========================================
# 5. EXECUÇÃO DO FLUXO MULTIAGENTES
# ==========================================
if __name__ == '__main__':
    groq_key = os.getenv('GROQ_API_KEY')

    # 1. Instanciamos a classe do Agente Especialista
    pesquisador_módulo = AgentePesquisadorWeb(api_key=groq_key)

    # 2. Passamos o grafo do especialista (`.graph`) para o construtor do Supervisor
    supervisor_módulo = AgenteSupervisorGeral(api_key=groq_key, subgrafo_pesquisador=pesquisador_módulo.graph)

    pergunta = "Pesquise na internet qual o preço atual da ação da Apple."
    print(f"Pergunta: {pergunta}\n")

    resposta = supervisor_módulo.executar(pergunta, thread_id='usuario_modulos_1')
    print("\n--- Resposta Final do Supervisor ---")
    print(resposta)
