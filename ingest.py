import os
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment file values
load_dotenv()

# HARDCODE FALLBACK: If the .env file wasn't found, this forces the system to see the keys
if not os.environ.get("MISTRAL_API_KEY"):
    os.environ["MISTRAL_API_KEY"] = "Q6RzkVc01R8gjFeSYflNYa7uQmQCwNnB"

# Initialize model explicitly passing the secret key parameter context 
embedding_model = MistralAIEmbeddings(
    model="mistral-embed",
    mistral_api_key=os.environ["MISTRAL_API_KEY"] # Forces explicit initialization
)

print("Loading the PDF file...")
loader = PyPDFLoader("deeplearning.pdf")
raw_documents = loader.load()

print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs = text_splitter.split_documents(raw_documents)

print("Processing embeddings and creating 'chroma-db' directory...")
vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)
print("Success! Your database folder has been created and populated.")
