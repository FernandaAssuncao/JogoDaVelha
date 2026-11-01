from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Importações do Ragas e Dataset
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevance

load_dotenv()
api_key = os.getenv("API_KEY")

model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)

embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)

documento = PyPDFLoader('Heitor Cortês Ferraz.pdf').load()

pedacos = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type='percentile'
).split_documents(documento)

recuperados = FAISS.from_documents(pedacos, embeddings).as_retriever(search_kwargs={"k": 2})

prompt_template = ChatPromptTemplate.from_messages([
    ('system',
     'Você é um assistente de manifestação de pessoa especifica do 0, responda as perguntas utilizando o conteudo fornecedido sobre a pessoa especifica.'),
    ('human', '{query}\nContexto: {context}\nResposta: ')
])

cadeia = prompt_template | model | StrOutputParser()


# Função ajustada para retornar também o contexto (necessário para o Ragas avaliar)
def executar_pipeline(pergunta: str):
    trecos = recuperados.invoke(pergunta)
    # Ragas espera uma lista de strings para o contexto
    lista_contextos = [um_treco.page_content for um_treco in trecos]
    contexto_str = '\n\n'.join(lista_contextos)

    resposta = cadeia.invoke({
        'query': pergunta,
        'context': contexto_str,
    })

    return resposta, lista_contextos


# --- ETAPA DE AVALIAÇÃO COM RAGAS ---
def rodar_avaliacao():
    pergunta_teste = 'Oque você acha da historia dos sonhos do heitor?'

    # Executa o seu RAG
    resposta, contextos = executar_pipeline(pergunta_teste)

    # Prepara os dados no formato que o Ragas exige (um dicionário transformado em Dataset)
    dados_teste = {
        "question": [pergunta_teste],
        "answer": [resposta],
        "contexts": [contextos],
    }

    dataset_avaliacao = Dataset.from_dict(dados_teste)

    print("Rodando avaliação com o Ragas...")

    # Roda a avaliação usando métricas de Fidelidade e Relevância
    resultado = evaluate(
        dataset=dataset_avaliacao,
        metrics=[faithfulness, answer_relevance],
        llm=model,  # O Ragas usa a mesma LLM para julgar
        embeddings=embeddings
    )

    print("\n--- RESULTADOS DA AVALIAÇÃO ---")
    print(resultado)


# Testando a aplicação e a avaliação
if __name__ == "__main__":
    rodar_avaliacao()
