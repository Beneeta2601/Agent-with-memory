# 🧠 AI Agent with Persistent Memory

An intelligent conversational AI agent built using **LangChain**, **Groq's Llama 3.3 70B**, **FAISS**, and **HuggingFace Embeddings**. Unlike traditional chatbots, this agent stores past conversations in a persistent vector database, allowing it to remember user information across sessions and deliver personalized, context-aware responses.

## ✨ Features

- 🧠 Persistent long-term memory using FAISS
- 💬 Context-aware conversations with conversation history
- 🔍 Semantic memory retrieval using HuggingFace embeddings
- 🤖 Powered by Groq's Llama 3.3 70B Versatile model
- 💾 Automatically saves new memories for future interactions
- ⚡ Fast similarity search for relevant past conversations
- 🔐 Secure API key management using `.env`

## 🛠️ Tech Stack

- Python
- LangChain
- Groq API (Llama 3.3 70B Versatile)
- FAISS Vector Database
- HuggingFace Embeddings (`all-MiniLM-L6-v2`)
- python-dotenv

## 🚀 How It Works

1. Loads an existing FAISS memory store or creates one if it doesn't exist.
2. Converts conversations into vector embeddings using HuggingFace.
3. Retrieves the most relevant past memories for every user query.
4. Combines retrieved memories with chat history to generate context-aware responses.
5. Stores each user-assistant interaction back into the FAISS index, enabling persistent memory across sessions.


## 🔑 Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

## ▶️ Run the Project

```bash
pip install -r requirements.txt
python main.py
```

## 📌 Example

**User:** My name is Penny. I like travelling.

**AI:** Nice to meet you, Penny!

Later...

**User:** What do I like to do?

**AI:** You previously mentioned that you like travelling.

## 🎯 Future Improvements

- Multi-user memory support
- Memory editing and deletion
- Web interface using Streamlit or Flask
- Voice-based conversations
- Memory categorization and summarization
- Cloud-based vector database integration


