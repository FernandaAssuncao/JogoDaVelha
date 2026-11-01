from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_experimental.text_splitter import SemanticChunker

load_dotenv()

api_key = os.getenv('API_KEY')

model = ChatGroq(model='openai/gpt-oss-20b', api_key=api_key)

embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

loader = PyPDFLoader('Regras_26_27_PT_BR_52925fd6d0.pdf')
documentos = loader.load()

print(f'Quantidade de paginas: {len(documentos)}')

print("\n===== TEXTO EXTRAÍDO =====\n")

print(documentos[0].page_content)


chunker = SemanticChunker(embeddings=embeddings,
                          breakpoint_threshold_type='percentile').split_documents(documentos)

print(f'Quantidade de chunks: {len(chunker)}')

vectorstore = FAISS.from_documents(chunker, embeddings)
retriver = vectorstore.as_retriever(search_kwargs={"k": 3})

pergunta = 'impedimento'

resultados = retriver.invoke(pergunta)

for i, resultado in enumerate(resultados, start=1):
    print(f'---Resultado {i}---')
    print('---Conteudo---')
    print(f'{resultado.page_content}')
    print('---Metada---')
    print(f'{resultado.metadata}')
