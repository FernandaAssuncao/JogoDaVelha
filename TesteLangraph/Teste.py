import os
import asyncio
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langchain.mcp import MCPAdapter

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


class AgentWebMCP:
    def __init__(self, mcp_tools, checkpointer):
        self.ferramentas = mcp_tools
        api_key = os.getenv('GROQ_API_KEY')
        self.model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)

        self.modelo_com_ferramentas = self.model.bind_tools(self.ferramentas)
        self.checkpointer = checkpointer

        self.app = self.construir_grafo()

    def construir_grafo(self):
        workflow = StateGraph(AgentState)

        def chamar_modelo(state: AgentState):
            todas_mensagens = state["messages"]

            # Mantém sempre o SystemMessage (posição 0) e pega apenas as últimas 6 mensagens do histórico
            if len(todas_mensagens) > 6:
                mensagens_para_enviar = [todas_mensagens[0]] + todas_mensagens[-6:]
            else:
                mensagens_para_enviar = todas_mensagens

            response = self.modelo_com_ferramentas.invoke(mensagens_para_enviar)
            return {"messages": [response]}

        workflow.add_node("chatbot", chamar_modelo)
        workflow.add_node("tools", ToolNode(self.ferramentas))

        workflow.set_entry_point("chatbot")
        workflow.add_conditional_edges(
            "chatbot",
            lambda state: "tools" if state["messages"][-1].tool_calls else END
        )
        workflow.add_edge("tools", "chatbot")

        # Compila passando o checkpointer assíncrono
        return workflow.compile(checkpointer=self.checkpointer, interrupt_before=["tools"])

    async def executar(self, pergunta: str, thread_id: str = 'sessao_default'):
        config = {'configurable': {'thread_id': thread_id}}

        estado_atual = await self.app.aget_state(config=config)

        if estado_atual.values and estado_atual.values.get("messages"):
            mensagens = [HumanMessage(content=pergunta)]
        else:
            prompt_sistema = SystemMessage(content="Você é um pesquisador autônomo especialista em busca na web.")
            mensagens = [prompt_sistema, HumanMessage(content=pergunta)]

        await self.app.ainvoke({"messages": mensagens}, config=config)

        while True:
            estado_atual = await self.app.aget_state(config)
            if not estado_atual.next:
                break

            ultima_mensagem = estado_atual.values["messages"][-1]

            # Corrigido: Removido o traço '-' e ajustado para '=' * 50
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

        estado_final = await self.app.aget_state(config)
        return estado_final.values["messages"][-1].content


async def main():
    tavily_key = os.getenv("TAVILY_API_KEY")
    mcp_endpoint = f"https://mcp.tavily.com/mcp/?tavilyApiKey={tavily_key}"

    async with MCPAdapter(mcp_endpoint) as adapter:
        raw_tools = await adapter.list_tools()

        # Filtro de segurança: garante que cada ferramenta possui um nome válido
        mcp_tools = [t for t in raw_tools if getattr(t, 'name', None)]

        # O AsyncSqliteSaver precisa ser inicializado dentro de um contexto assíncrono (async with)
        async with AsyncSqliteSaver.from_conn_string('BaseTesteMCP.db') as checkpointer:
            # Inicializa a tabela do checkpointer se necessário
            await checkpointer.setup()

            agente = AgentWebMCP(mcp_tools, checkpointer)

            pergunta = "Quais são as últimas notícias sobre Inteligência Artificial hoje?"
            resposta = await agente.executar(pergunta, thread_id='usuario_mcp')
            print("\n--- Resposta do Agente ---")
            print(resposta)


if __name__ == '__main__':
    asyncio.run(main())
