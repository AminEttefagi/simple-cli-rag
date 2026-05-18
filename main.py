import os
import httpx
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file
load_dotenv()

# Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
PDF_FILE_PATH = "data/document.pdf"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "baidu/cobuddy:free"

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY is not set. Please check your .env file.")


def format_docs(docs):
    """Utility function to combine retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


def setup_rag_pipeline():
    """Initializes and returns the RAG pipeline."""

    print("[1/4] Loading PDF Document...")
    if not os.path.exists(PDF_FILE_PATH):
        raise FileNotFoundError(f"PDF file not found at {PDF_FILE_PATH}")

    loader = PyPDFLoader(PDF_FILE_PATH)
    docs = loader.load()

    print("[2/4] Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    print("[3/4] Creating Embeddings and local FAISS Vector Store...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever()

    print("[4/4] Configuring LLM and creating pipeline...")
    # Custom HTTP client to handle network instability and proxy drops
    custom_http_client = httpx.Client(
        timeout=60.0,
        limits=httpx.Limits(max_keepalive_connections=5, keepalive_expiry=2.0)
    )

    llm = ChatOpenAI(
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
        model_name=LLM_MODEL_NAME,
        model_kwargs={"extra_body": {"reasoning": {"enabled": True}}},
        temperature=0.3,
        max_retries=3,
        http_client=custom_http_client
    )

    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Keep the answer concise.\n\n"
        "Context: {context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # LCEL Pipeline construction
    rag_chain = (
            {"context": retriever | format_docs, "input": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    return rag_chain


def main():
    try:
        rag_chain = setup_rag_pipeline()
    except Exception as e:
        print(f"Error during setup: {e}")
        return

    print("\n" + "=" * 50)
    print(" RAG System is Ready! You can now query the PDF.")
    print("=" * 50)

    while True:
        try:
            user_query = input("\nAsk a question (or type 'exit' to quit): ")
            if user_query.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break

            if not user_query.strip():
                continue

            print("\nThinking...")
            response = rag_chain.invoke(user_query)

            print("-" * 40)
            print("🤖 Answer:")
            print(response)
            print("-" * 40)

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred during generation: {e}")


if __name__ == "__main__":
    main()