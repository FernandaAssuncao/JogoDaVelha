from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers import MultiQueryRetriever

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

vectorstore = FAISS.from_documents(pedacos, embeddings)

recuperados = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
    llm=model
)

prompt_template = ChatPromptTemplate.from_messages([
    ('system', 'Você é um assistente de manifestação de pessoa especifica do 0, responda as perguntas utilizando o conteudo fornecedido sobre a pessoa especifica. O heitor é uma PESSOA.'),
    ('human', '{query}\nContexto: {context}\nResposta: ')
])

prompt_reescrita = ChatPromptTemplate.from_messages([
    ('system', 'Você é um assistente especialista em otimizar buscas em documentos. Reescreva a pergunta do usuário abaixo para que ela vire uma frase direta focada em buscar termos-chave em um texto de história pessoal.'),
    ('human', '{query}')
])

cadeia = prompt_template | model | StrOutputParser()


cadeia_reescrita = prompt_reescrita | model | StrOutputParser()


def responder(pergunta:str):
    trecos = recuperados.invoke(pergunta)
    contexto = '\n\n'.join(um_treco.page_content for um_treco in trecos)
    return cadeia.invoke({
        'query': pergunta,
        'context': contexto,
    })
print(responder('Qual a nacionalidade do heitor?'))
