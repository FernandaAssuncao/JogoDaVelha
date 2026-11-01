from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from transformers import AutoTokenizer

load_dotenv()
api_key = os.getenv('API_KEY')

modelo = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documento = PyPDFLoader('Regras_26_27_PT_BR_52925fd6d0.pdf').load()

tokenizador = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

pedacos = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer=tokenizador,
    chunk_size=512,
    chunk_overlap=100
).split_documents(documento)

recuperados = FAISS.from_documents(pedacos, embeddings).as_retriever(search_kwargs={"k": 2})

prompt_consulta = ChatPromptTemplate.from_messages(
    [
        ('system', 'Você é um assistente de futebol.Responda apenas utilizando o conteudo fornecido abaixo.'),
        ('human', '{query}\nContexto: {context}\nResposta: ')
    ]
)

cadeia = prompt_consulta | modelo | StrOutputParser()

def responder(pergunta: str):
    trecos = recuperados.invoke(pergunta)
    print(f"\n--- {len(trecos)} CHUNKS RECUPERADOS ---")
    for i, chunk in enumerate(trecos, 1):
        print(f"\n[Chunk {i} - Pág {chunk.metadata.get('page', 'N/A')}]:")
        print(chunk.page_content)
    print("-----------------------------\n")
    contexto = '\n\n'.join(um_trecho.page_content for um_trecho in trecos)
    return cadeia.invoke({
        'query': pergunta,
        'context': contexto,
    })
print(responder('Quando um gol é impedimento?'))
