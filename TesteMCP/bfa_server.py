import requests
from bs4 import BeautifulSoup
from fastmcp import FastMCP

# Inicializa o servidor MCP com o conceito de BFA
mcp = FastMCP("WebResearchBFA")


@mcp.tool()
def buscar_e_resumir_web(query: str) -> str:
    """Realiza uma busca na internet, seleciona o melhor link e extrai o texto de forma limpa."""
    from langchain_community.tools.tavily_search import TavilySearchResults

    try:
        # 1. O BFA gerencia a busca
        search = TavilySearchResults(max_results=1)
        resultados = search.invoke({"query": query})

        if not resultados:
            return "BFA_AVISO: Nenhum resultado encontrado para a busca."

        melhor_url = resultados["url"]

        # 2. O BFA executa o Scraping internamente de forma automática (Encapsulamento)
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(melhor_url, headers=headers, timeout=8)

        if response.status_code != 200:
            return f"BFA_AVISO: Falha ao acessar a página {melhor_url}."

        soup = BeautifulSoup(response.text, 'html.parser')
        for script_or_style in soup(["script", "style", "header", "footer", "nav"]):
            script_or_style.decompose()

        texto = soup.get_text(separator=' ')
        linhas = (line.strip() for line in texto.splitlines())
        texto_limpo = '\n'.join(chunk for chunk in linhas if chunk)

        # 3. O BFA garante a governança de tokens limitando o retorno antes de enviar para a IA
        return f"=== RELATÓRIO DO SERVIDOR BFA (MCP) ===\nFonte: {melhor_url}\n\n{texto_limpo[:2500]}"

    except Exception as e:
        return f"BFA_ERRO: Falha ao processar requisição: {str(e)}"


if __name__ == "__main__":
    # Inicia o transporte do servidor via Stdio (padrão do ecossistema MCP)
    mcp.run()
