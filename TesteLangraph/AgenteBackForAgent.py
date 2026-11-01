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


# =========================================================================
# 1. CAMADA BFA (Backend for Agents) - A única que mexe com sistemas brutas
# =========================================================================
class WebResearchBFA:
    """
    O BFA atua como uma Fachada Segura. Ele resolve a engenharia de dados,
    limpa o HTML, trata exceções e devolve um formato mastigado para o Agente.
    """

    @staticmethod
    def buscar_conteudo_relevante(termo_busca: str) -> str:
        # 1. Chame seu provedor de busca interno (Ex: Tavily)
        from langchain_community.tools.tavily_search import TavilySearchResults
        try:
            search = TavilySearchResults(max_results=2)
            resultados_busca = search.invoke({"query": termo_busca})

            # Se a busca falhar ou vier vazia
            if not resultados_busca:
                return "Nenhum resultado encontrado para esta busca."

            # 2. O BFA toma a decisão executiva de raspar o melhor link automaticamente
            # Evitando que o agente precise gastar tokens decidindo e chamando 2 ferramentas
            melhor_url = resultados_busca[0].get("url")
            conteudo_limpo = WebResearchBFA._raspar_pagina(melhor_url)

            # 3. O BFA monta um relatório estruturado e consolidado
            relatorio_bfa = f"--- RELATÓRIO DO BFA ---\n"
            relatorio_bfa += f"Fonte Principal Analisada: {melhor_url}\n"
            relatorio_bfa += f"Conteúdo Extraído:\n{conteudo_limpo}\n"
            return relatorio_bfa

        except Exception as e:
            return f"Erro interno do BFA ao processar a pesquisa: {str(e)}"

    @staticmethod
    def _raspar_pagina(url: str) -> str:
        """Método privado do BFA. O Agente nem sabe que isso existe."""
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            response = requests.get(url, headers=headers, timeout=10)

            if response.status_code != 200:
                return f"[Aviso BFA] Não foi possível acessar o conteúdo da URL."

            soup = BeautifulSoup(response.text, 'html.parser')
            for script_or_style in soup(["script", "style", "header", "footer", "nav"]):
                script_or_style.decompose()

            texto = soup.get_text(separator=' ')
            linhas = (line.strip() for line in texto.splitlines())
            texto_limpo = '\n'.join(chunk for chunk in linhas if chunk)

            # O BFA garante a governança de tamanho de contexto truncando o dado aqui
            return texto_limpo[:3000]
        except Exception:
            return "[Aviso BFA] Erro na extração de texto do servidor secundário."


# =========================================================================
# 2. FERRAMENTA UNIFICADA DO AGENTE (Aponta exclusivamente para o BFA)
# =========================================================================
@tool
def pesquisar_informacao_atualizada(assunto: str) -> str:
    """Dispara uma pesquisa automatizada no ecossistema de dados para trazer um resumo limpo sobre o assunto."""
    # O agente não faz requisições HTTP, ele delega para o contrato do BFA
    return WebResearchBFA.buscar_conteudo_relevante(assunto)


# O agente agora gerencia e decide sobre apenas UMA ferramenta simplificada
ferramentas = [pesquisar_informacao_atualizada]


# =========================================================================
# 3. ESTRUTURA DO AGENTE (LangGraph protegido pelo BFA)
# =========================================================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


class AgenteWeb:
    def __init__(self):
        api_key = os.getenv('GROQ_API_KEY')
        self.model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)
        self.modelo_com_ferramentas = self.model.bind_tools(ferramentas)

        self.conn = sqlite3.connect('baseTesteBack.db', check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)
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

    def executar(self, pergunta: str, thread_id: str = 'sessao_default'):
        config = {"configurable": {"thread_id": thread_id}}

        # Prompt simplificado: O agente não precisa gerenciar fluxo de raspagem (Scrape)
        prompt_sistema = SystemMessage(content="""
        Você é um assistente de inteligência corporativa. 
        Sua missão é responder à dúvida do usuário buscando informações consolidadas.

        Você NÃO lida com requisições HTTP, seletores HTML ou paginação.
        Para qualquer dúvida factual, use a ferramenta `pesquisar_informacao_atualizada`. 
        Ela consultará nossa camada de inteligência (BFA) e trará os dados prontos.
        """)

        # Tratamento especial do LangGraph para evitar duplicar SystemMessages em sessões salvas
        estado_atual = self.app.get_state(config)
        if estado_atual.values and estado_atual.values.get("messages"):
            mensagens = [HumanMessage(content=pergunta)]
        else:
            mensagens = [prompt_sistema, HumanMessage(content=pergunta)]

        self.app.invoke({"messages": mensagens}, config=config)

        while True:
            estado_atual = self.app.get_state(config)
            if not estado_atual.next:
                break
            ultima_mensagem = estado_atual.values["messages"][-1]

            print("\n" + "=" * 50)
            print("Pausa de Aprovação Humana (HITL) - Gateway BFA")
            print("O agente solicitou acesso à camada de dados:")

            for call in ultima_mensagem.tool_calls:
                print(f" -> Operação BFA: {call['name']}")
                print(f" -> Payload enviado: {call['args']}")
            print("=" * 50)
            decisao = input("Deseja autorizar a execução do BFA? (s/n): ").strip().lower()

            if decisao == 's':
                print("\n[INFO] Requisição ao BFA autorizada...")
                self.app.invoke(None, config=config)
            else:
                print("\n[INFO] Requisição negada pelo operador.")
                return "A execução foi cancelada pelo operador humano."

        estado_final = self.app.get_state(config)
        return estado_final.values["messages"][-1].content


# ==========================================
# 4. EXECUÇÃO
# ==========================================
if __name__ == '__main__':
    agente = AgenteWeb()

    # Teste 1: Pergunta Histórica (Usa a memória do SqliteSaver)
    pergunta1 = "Quais são as ultimas atualizações do GIMINI?"
    print(f"Pergunta: {pergunta1}\n")
    resposta1 = agente.executar(pergunta1, thread_id='usuario_1')
    print(f"--- Resposta do Agente ---\n{resposta1}\n")
