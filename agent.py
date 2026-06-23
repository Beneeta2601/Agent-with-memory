import os
import warnings
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.prompts import PromptTemplate 


warnings.filterwarnings("ignore", category=DeprecationWarning)


load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("❌ GROQ_API_KEY not found in .env file.")
    print("Create a .env file with: GROQ_API_KEY=gsk_...")
    exit(1)

print("✅ API key loaded successfully.")


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    groq_api_key=api_key
)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

FAISS_INDEX_PATH = "faiss_index"

if os.path.exists(FAISS_INDEX_PATH):
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("✅ Loaded existing memory store.")
else:
    initial_docs = [Document(page_content="The user likes hiking and outdoor activities.")]
    vectorstore = FAISS.from_documents(initial_docs, embeddings)
    print("✅ Created new memory store.")

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

custom_template = """You are a helpful assistant with excellent memory. 
Use the following pieces of context (which may contain facts about the user) to answer the user's question.

IMPORTANT INSTRUCTIONS:
- If the user tells you something about themselves (name, preferences, life events), always acknowledge and remember it.
- NEVER say "I don't have a name" or "I'm an AI assistant" unless specifically asked about yourself.
- When the user gives personal information, respond warmly (e.g., "Nice to meet you, [name]!" or "Got it, you love Korean food!").
- Later, when asked, recall those facts accurately.

Relevant past memories:
{context}

Chat history:
{chat_history}

User: {question}
Assistant:"""

PROMPT = PromptTemplate(
    template=custom_template,
    input_variables=["context", "chat_history", "question"]
)

qa_chain = ConversationalRetrievalChain.from_llm(
    llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    memory=memory,
    combine_docs_chain_kwargs={"prompt": PROMPT},
    verbose=False
)

def remember(question: str, answer: str):
    """Store user‑assistant exchange as a document for future recall."""
    new_memory = Document(
        page_content=f"User said: '{question}'. Assistant responded: '{answer}'"
    )
    vectorstore.add_documents([new_memory])
    vectorstore.save_local(FAISS_INDEX_PATH)
    print("🧠 Memory updated!")

print("\n🤖 AI Agent with Persistent Memory 🤖")
print("Type 'quit' to exit\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    result = qa_chain({"question": user_input})
    ai_response = result["answer"]
    print(f"AI: {ai_response}")
    remember(user_input, ai_response)