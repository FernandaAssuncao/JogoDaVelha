import os
import asyncio
import sqlite3
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langchain.mcp import MCPAdapter

load_dotenv()
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


class AgentWebMCP:
    def __init__(self, mcp_tools):
        self.ferramentas = mcp_tools
        api_key = os.getenv('GROQ_API_KEY')
        self.model = ChatGroq(model='openai/gpt-oss-120b', api_key=api_key)

        self.modelo_com_ferramentas = self.model.bind_tools(self.ferramentas)

        self.checkpointer = AsyncSqliteSaver.from_conn_string('BaseTesteMCP.db')

        self.app = self.construir_grafo()

    def construir_grafo(self):
        workflow = StateGraph(AgentState)

        def chamar_modelo(state: AgentState):
            response = self.modelo_com_ferramentas.invoke(state["messages"])
            return {"messages": [response]}

        workflow.add_node("chatbot", chamar_modelo)
        # 3. Passa as ferramentas do MCP para o nó do LangGraph
        workflow.add_node("tools", ToolNode(self.ferramentas))

        workflow.set_entry_point("chatbot")
        workflow.add_conditional_edges(
            "chatbot",
            lambda state: "tools" if state["messages"][-1].tool_calls else END
        )
        workflow.add_edge("tools", "chatbot")

        return workflow.compile(checkpointer=self.checkpointer, interrupt_before=["tools"])

    async def executar(self, pergunta:str, thread_id: str = 'sessao_default'):
        config = {'configurable': {'thread_id': thread_id}}

        estado_atual = self.app.get_state(config=config)

        if estado_atual.values and estado_atual.values.get("messages"):
            mensagens = [HumanMessage(content=pergunta)]
        else:
            prompt_sistema = SystemMessage(content="Você é um pesquisador autônomo especialista em busca na web.")
            mensagens = [prompt_sistema, HumanMessage(content=pergunta)]

            # Chamada assíncrona do grafo devido ao comportamento do adaptador MCP
        await self.app.ainvoke({"messages": mensagens}, config=config)

        while True:
            estado_atual = self.app.get_state(config)
            if not estado_atual.next:
                break

            ultima_mensagem = estado_atual.values["messages"][-1]
            print("\n" + "=" * 50)
            print("Pausa de Aprovação Humana (HITL)")
            print("O agente quer executar a(s) seguinte(s) ferramenta(s) do MCP:")
            for call in ultima_mensagem.tool_calls:
                print(f" -> Ferramenta: {call['name']}")
                print(f" -> Argumentos: {call['args']}")
            print("=" * 50)

            decisao = input("Deseja autorizar a execução? (s/n): ").strip().lower()
            if decisao == 's':
                print("\n[INFO] Ação APROVADA. Continuando...")
                await self.app.ainvoke(None, config=config)
            else:
                print("\n[INFO] Ação REJEITADA.")
                return "A execução foi cancelada pelo operador humano."

        estado_final = self.app.get_state(config)
        return estado_final.values["messages"][-1].content


async def main():
    # Exemplo: Conectando a um servidor MCP de buscas oficial (como a API do Brave Search ou Tavily em modo MCP)
    # O MCPAdapter gerencia a conexão, handshake e negociação de protocolos em segundo plano.
    tavily_key = os.getenv("TAVILY_API_KEY")

    # Montando o endpoint exato e homologado da Tavily para MCP
    mcp_endpoint = f"https://mcp.tavily.com/mcp/?tavilyApiKey={tavily_key}"

    # Agora a conexão direta funcionará sem passar por redirecionamentos
    async with MCPAdapter(mcp_endpoint) as adapter:
        # Descobre dinamicamente TODAS as ferramentas que aquele servidor disponibiliza
        mcp_tools = await adapter.list_tools()

        # Inicializa o agente passando as ferramentas injetadas pelo MCP
        agente = AgentWebMCP(mcp_tools)

        pergunta = "Quais são as últimas notícias sobre Inteligência Artificial hoje?"
        resposta = await agente.executar(pergunta, thread_id='usuario_mcp')
        print("\n--- Resposta do Agente ---")
        print(resposta)

if __name__ == '__main__':
    asyncio.run(main())
