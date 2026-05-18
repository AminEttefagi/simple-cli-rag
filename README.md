# 📚 Simple CLI RAG Engine 🤖📄

A lightweight, terminal-based Retrieval-Augmented Generation (RAG) system built with modern LangChain architecture.

---

## ✨ Features

- **100% Free Inference:**  
  Uses OpenRouter free models.

- **Local Embeddings:**  
  Uses `sentence-transformers/all-MiniLM-L6-v2`

- **In-Memory Vector Store:**  
  Powered by FAISS.

---

## 🛠 Tech Stack

- Python 3.10+
- LangChain
- FAISS
- PyPDF
- OpenRouter

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/AminEttefagi/simple-cli-rag.git

cd simple-cli-rag
```

## 2. Set Up a Virtual Environment

### Linux/macOS

```bash
python -m venv venv

source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configuration

Create `.env` file:

```bash
cp .env.example .env
```

Add your API key:

```env
OPENROUTER_API_KEY="sk-or-v1-your-api-key-here"
```

---

## 5. Add Your Data

```plaintext
simple-cli-rag/
├── data/
│   └── document.pdf
├── rag_engine.py
└── ...
```

---

## 6. Run the Engine

```bash
python rag_engine.py
```

---

# 📁 Project Structure

```plaintext
simple-cli-rag/
├── data/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── rag_engine.py
```

---

# 🤝 Contributing

Contributions are welcome!

---

# 📄 License & Author

Created by **Amin Ettefaghi**

MIT License