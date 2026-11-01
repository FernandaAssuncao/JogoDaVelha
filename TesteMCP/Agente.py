# agentes.py
import os
import sqlite3
import asyncio
from typing import TypedDict, Annotated
from langchain_core.tools import StructuredTool
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ==========================================
# CONEXÃO CLIENTE MCP -> AGENTE
# ==========================================
async def carregar_ferramentas_do_bfa_mcp():
    """Conecta ao servidor BFA externo e converte em ferramentas LangChain."""
    # Define como o agente inicia o servidor em segundo plano
    parametros_servidor = StdioServerParameters(
        command="python",
        args=["bfa_server.py"]
    )

    # Criamos o gerenciador de contexto do cliente nativo do MCP
    async with stdio_client(parametros_servidor) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as sessao:
            await sessao.initialize()

            # Lista as ferramentas disponíveis expostas pelo Servidor BFA
            ferramentas_mcp = await sessao.list_tools()

            # Convertemos dinamicamente o contrato do MCP para o formato @tool do LangChain
          # Certifique-se de importar no topo do arquivo

            ferramentas_convertidas = []
            for t in ferramentas_mcp.tools:
                # Criamos a função que envelopa a chamada remota do MCP
                def mcp_tool_wrapper(query: str) -> str:
                    return asyncio.run(sessao.call_tool(t.name, arguments={"query": query})).content.text

                # Criamos a ferramenta usando o construtor explícito do LangChain.
                # Isso contorna a obrigatoriedade de docstrings físicas no código!
                ferramenta_langchain = StructuredTool.from_function(
                    func=mcp_tool_wrapper,
                    name=t.name,
                    description=t.description or f"Ferramenta remota para operação: {t.name}"
                )

                ferramentas_convertidas.append(ferramenta_langchain)

            return ferramentas_convertidas


# ==========================================
# CLASSES DOS AGENTES (Grafo LangGraph)
# ==========================================
class AgentePesquisadorWeb:
    def __init__(self, api_key: str, ferramentas_bfa):
        self.model = ChatGroq(model='openai/gpt-oss-120b', api_key=api_key)
        # O agente só enxerga o contrato unificado fornecido pelo servidor MCP
        self.model_com_ferramentas = self.model.bind_tools(ferramentas_bfa)
        self.ferramentas = ferramentas_bfa
        self.graph = self._construir_grafo()

    def _chamar_modelo_pesquisa(self, state: AgentState):
        mensagens_recentes = state["messages"][-4:]
        mensagens_envio = [
                              SystemMessage(content="""Você é o Agente Pesquisador. 
            Analise os dados extraídos do Servidor BFA (MCP) de forma resumida e objetiva.""")
                          ] + mensagens_recentes

        response = self.model_com_ferramentas.invoke(mensagens_envio)
        return {"messages": [response]}

    def _construir_grafo(self):
        sub_workflow = StateGraph(AgentState)
        sub_workflow.add_node("pesquisador_core", self._chamar_modelo_pesquisa)
        sub_workflow.add_node("ferramentas_mcp", ToolNode(self.ferramentas))

        sub_workflow.set_entry_point("pesquisador_core")
        sub_workflow.add_conditional_edges(
            "pesquisador_core",
            lambda state: "ferramentas_mcp" if state["messages"][-1].tool_calls else END
        )
        sub_workflow.add_edge("ferramentas_mcp", "pesquisador_core")
        return sub_workflow.compile()


class AgenteSupervisorGeral:
    def __init__(self, api_key: str, subgrafo_pesquisador):
        self.model = ChatGroq(model='openai/gpt-oss-120b', api_key=api_key)
        self.subgrafo_pesquisador = subgrafo_pesquisador
        self.conn = sqlite3.connect('baseTesteIA.db', check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)
        self.checkpointer.setup()
        self.app = self._construir_super_grafo()

    def _chamar_supervisor(self, state: AgentState):
        response = self.model.invoke(state["messages"])
        return {"messages": [response]}

    def _rotear_supervisor(self, state: AgentState):
        ultima_msg = state["messages"][-1].content.lower()
        if "[chamar_pesquisador]" in ultima_msg:
            return "nó_agente_pesquisador"
        return END

    def _construir_super_grafo(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("supervisor_core", self._chamar_supervisor)
        workflow.add_node("nó_agente_pesquisador", self.subgrafo_pesquisador)

        workflow.set_entry_point("supervisor_core")
        workflow.add_conditional_edges("supervisor_core", self._rotear_supervisor)
        workflow.add_edge("nó_agente_pesquisador", "supervisor_core")

        return workflow.compile(checkpointer=self.checkpointer, interrupt_before=["nó_agente_pesquisador"])

    def executar(self, pergunta: str, thread_id: str = 'sessao_mcp'):
        config = {"configurable": {"thread_id": thread_id}}
        estado_atual = self.app.get_state(config)

        if estado_atual.values and estado_atual.values.get("messages"):
            mensagens = [HumanMessage(content=pergunta)]
        else:
            prompt_sistema = SystemMessage(content="""Você é o Agente Supervisor.
            Se precisar de dados da internet, responda EXATAMENTE com: [CHAMAR_PESQUISADOR] seguido do termo.""")
            mensagens = [prompt_sistema, HumanMessage(content=pergunta)]

        self.app.invoke({"messages": mensagens}, config=config)

        while True:
            estado_atual = self.app.get_state(config)
            if not estado_atual.next:
                break

            print("\n" + "=" * 50)
            print("Pausa HITL - Ativação do Agente com Ferramentas Remotas MCP")
            print("=" * 50)

            decisao = input("Deseja autorizar a ativação? (s/n): ").strip().lower()
            if decisao == 's':
                self.app.invoke(None, config=config)
            else:
                return "Interrompido pelo operador."

        estado_final = self.app.get_state(config)
        return estado_final.values["messages"][-1].content


# ==========================================
# EXECUÇÃO ASSÍNCRONA PRINCIPAL
# ==========================================
async def main():
    groq_key = os.getenv('GROQ_API_KEY')

    print("[INFO] Conectando ao Servidor BFA via Protocolo MCP...")
    # Importa de forma limpa e transparente as ferramentas do servidor
    ferramentas_bfa = await carregar_ferramentas_do_bfa_mcp()

    # Inicializa os agentes acoplados com as capacidades MCP
    pesquisador_modulo = AgentePesquisadorWeb(api_key=groq_key, ferramentas_bfa=ferramentas_bfa)
    supervisor = AgenteSupervisorGeral(api_key=groq_key, subgrafo_pesquisador=pesquisador_modulo.graph)

    pergunta = "Como funciona o trasnporte em  paris?"
    print(f"\nPergunta do Usuário: {pergunta}")

    resposta = supervisor.executar(pergunta, thread_id='teste')
    print("\n--- Resposta Final do Supervisor ---")
    print(resposta)


if __name__ == '__main__':
    asyncio.run(main())
