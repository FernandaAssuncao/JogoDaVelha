from fastapi import FastAPI, status, HTTPException
from pydantic import BaseModel
from typing import Optional

# 1. Inicializa o aplicativo da API
app = FastAPI(title="Minha Primeira API", description="Uma API simples e profissional")


# 2. Define a estrutura de dados que a API aceita receber (Schema)
class Item(BaseModel):
    nome: str
    preco: float
    descricao: Optional[str] = None


# 3. Rota GET de boas-vindas (Acesse: http://127.0.0)
@app.get("/", status_code=status.HTTP_200_OK)
def ler_raiz():
    return {"mensagem": "Olá, Mundo! Minha API do FastAPI está funcionando!"}


# 4. Rota GET com parâmetro na URL (Acesse: http://127.0.0usuarios/5)
@app.get("/usuarios/{usuario_id}", status_code=status.HTTP_200_OK)
def ler_usuario(usuario_id: int):
    if usuario_id <= 0:
        raise HTTPException(status_code=400, detail='O ID do utilizador deve ser maior que 0.')
    return {
        "usuario_id": usuario_id,
        "status": "ativo",
        "permissao": "comum"
    }


# 5. Rota POST para receber dados externos e simular uma criação
@app.post("/produtos/", status_code=status.HTTP_201_CREATED)
def criar_produto(item: Item):
    # Aqui você poderia salvar esses dados em um banco de dados real
    preco_com_desconto = item.preco * 0.9

    return {
        "mensagem": "Produto processado com sucesso!",
        "produto_recebido": item.nome,
        "preco_sugerido_com_desconto": preco_com_desconto
    }

@app.get("/produtos/", status_code=status.HTTP_200_OK)
def listar_produtos(
        categoria: Optional[str] = None,
        limite: int = 10,
        ordenar_por_preco: bool = False
):
    """
        Exemplo de uso:
        http://127.0.0.1:8000/produtos/?categoria=livros&limite=5&ordenar_por_preco=true
        """

    # Simulação de dados vindos de uma base de dados
    produtos = [
        {"nome": "Notebook", "categoria": "eletronicos", "preco": 3500.0},
        {"nome": "Mouse", "categoria": "eletronicos", "preco": 100.0},
        {"nome": "Python Fluente", "categoria": "livros", "preco": 120.0},
    ]

    # Filtrando por categoria (se o utilizador informou o parâmetro)
    if categoria:
        produtos = [p for p in produtos if p["categoria"] == categoria.lower()]

    # Limitando a quantidade de resultados
    produtos_limitados = produtos[:limite]

    return {
        "filtro_aplicado": categoria,
        "limite": limite,
        "total_encontrado": len(produtos_limitados),
        "resultados": produtos_limitados
    }


# 6. Código para permitir rodar o script direto pelo botão 'Run' do PyCharm/VS Code
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
