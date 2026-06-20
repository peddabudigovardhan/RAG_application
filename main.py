import os
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = "Q6RzkVc01R8gjFeSYflNYa7uQmQCwNnB"

embedding_model = MistralAIEmbeddings(model="mistral-embed")

vector_store = Chroma(
    persist_directory=r"C:\Users\pgova\OneDrive\Desktop\RAG\chroma-db",
    embedding_function=embedding_model
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 1}
)

llm = ChatMistralAI(model="mistral-small-latest")

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI assistant. Answer the user's question accurately. If the provided context helps, use it. Otherwise, answer using your general knowledge."
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}"
        )
    ]
)

print("RAG system successfully updated via PowerShell script!")
print("Type your question below (or type '0' to exit):\n")

while True:
    query = input("User: ").strip()
    if query == "0":
        print("Exiting...")
        break
    if not query:
        continue

    docs = retriever.invoke(query)
    context_str = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = prompt.invoke({'context': context_str, 'question': query})
    response = llm.invoke(final_prompt)
    print(f"AI: {response.content}\n")
