from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings

embedding_model = MistralAIEmbeddings(model="mistral-embed")
vector_store = Chroma(
    persist_directory=r"C:\Users\pgova\OneDrive\Desktop\RAG\chroma-db",
    embedding_function=embedding_model
)

# Print out total document chunks saved inside the database
print("Total documents in database:", len(vector_store.get()['ids']))
