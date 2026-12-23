from dotenv import load_dotenv
load_dotenv()
import os
import smtplib
import time
from email.mime.text import MIMEText
from typing import TypedDict

from google import genai
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import StateGraph, END

# SECTION 2: CONFIGURATION - DYNAMIC PATHS & API SETUP
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_FOLDER = os.path.join(BASE_DIR, "RAG DOC")
VECTOR_STORE_FOLDER = os.path.join(PDF_FOLDER, "vector_store")
EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_CHAT_MODEL = "qwen2.5:latest"
TOP_K = 8  # Increased from 4 so financial tables aren't missed

# Paste your actual AIzaSy... key here (or leave as-is to use Ollama directly)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-3.5-flash-lite"

ai_client = genai.Client(api_key=GEMINI_API_KEY)
ollama_llm = ChatOllama(model=OLLAMA_CHAT_MODEL, temperature=0)

# Email setup
SENDER_EMAIL = os.getenv("SENDER_EMAIL", "sender@example.com")
SENDER_APP_PASSWORD = os.getenv("SENDER_APP_PASSWORD", "")
HELPDESK_EMAIL = os.getenv("HELPDESK_EMAIL", "helpdesk@example.com")

CANNOT_ANSWER_PHRASE = "I_DONT_KNOW"


# SECTION 3: LANGGRAPH STATE DEFINITION
class AgentState(TypedDict):
    question: str
    context: str
    answer: str
    final_response: str
    escalated: bool


# SECTION 4: INITIALIZE EMBEDDINGS & VECTOR STORE
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
vector_store = FAISS.load_local(
    VECTOR_STORE_FOLDER,
    embeddings,
    allow_dangerous_deserialization=True
)


# SECTION 5: NODE 1 - RETRIEVE CONTEXT FROM VECTOR STORE
def retrieve_node(state: AgentState) -> AgentState:
    print("\n[NODE] retrieve_node - searching vector store...")
    results = vector_store.similarity_search(state["question"], k=TOP_K)
    context_text = "\n\n---\n\n".join([doc.page_content for doc in results])
    print(f"  -> Retrieved {len(results)} chunks ({len(context_text)} chars)")
    state["context"] = context_text
    return state


# SECTION 6: NODE 2 - GENERATE ANSWER VIA GEMINI (WITH OLLAMA FALLBACK)
def generate_answer_node(state: AgentState) -> AgentState:
    prompt = f"""You are a helpful financial and document analyst assistant. Answer the user's question using ONLY the PDF context below.

Rules:
- Look carefully through tables, numbers, and line items in the context.
- If the context contains relevant numbers or facts that answer the question, provide a clear, concise answer.
- ONLY if the context has completely unrelated information and cannot answer the question at all, reply with: {CANNOT_ANSWER_PHRASE}

Context:
{state['context']}

Question: {state['question']}

Answer:"""

    # Skip Gemini call if placeholder key hasn't been replaced
    api_failed = False
    if not GEMINI_API_KEY or "YOUR_NEW" in GEMINI_API_KEY:
        print("\n[NODE] generate_answer_node - no valid Gemini key set, using Ollama directly...")
        api_failed = True
    else:
        print(f"\n[NODE] generate_answer_node - asking {GEMINI_MODEL} via official SDK...")
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = ai_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                )
                if response and response.text:
                    state["answer"] = response.text.strip()
                    return state
                else:
                    state["answer"] = CANNOT_ANSWER_PHRASE
                    return state
            except Exception as e:
                error_msg = str(e)
                print(f"  [API ERROR] {error_msg}")

                if any(code in error_msg for code in ["400", "401", "403", "404"]):
                    print("  [FATAL API ERROR] Switching to local Ollama fallback...")
                    api_failed = True
                    break

                if attempt < max_retries - 1:
                    print(f"  [RATE LIMIT / TRANSIENT ERROR] Sleeping 5s... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(5)
                else:
                    print("  [API RETRIES EXHAUSTED] Switching to local Ollama fallback...")
                    api_failed = True

    if api_failed:
        try:
            print(f"  [FALLBACK] Generating answer locally with Ollama ({OLLAMA_CHAT_MODEL})...")
            ollama_response = ollama_llm.invoke(prompt)
            if ollama_response and ollama_response.content:
                state["answer"] = ollama_response.content.strip()
                return state
        except Exception as ollama_err:
            print(f"  [OLLAMA FALLBACK ERROR] {ollama_err}")

    state["answer"] = CANNOT_ANSWER_PHRASE
    return state


# SECTION 7: CONDITIONAL ROUTER
def decide_next_step(state: AgentState) -> str:
    if CANNOT_ANSWER_PHRASE in state["answer"]:
        print("[ROUTER] Could not answer -> routing to send_email_node")
        return "send_email"
    else:
        print("[ROUTER] Answered successfully -> routing to respond_node")
        return "respond"


# SECTION 8: NODE 3a - RESPOND TO USER
def respond_node(state: AgentState) -> AgentState:
    print("[NODE] respond_node - preparing final answer for user")
    state["final_response"] = state["answer"]
    state["escalated"] = False
    return state


# SECTION 9: NODE 3b - SEND EMAIL TO HELP DESK
def send_email_node(state: AgentState) -> AgentState:
    print("[NODE] send_email_node - emailing the Help Desk team...")
    subject = "Unanswered RAG Bot Question - Needs Human Help"
    body = (
        f"The RAG bot could not answer the following user question from the available PDF documents:\n\n"
        f"Question: {state['question']}\n\n"
        f"Please follow up with the user directly."
    )

    message = MIMEText(body)
    message["Subject"] = subject
    message["From"] = SENDER_EMAIL
    message["To"] = HELPDESK_EMAIL

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
            server.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
            server.sendmail(SENDER_EMAIL, HELPDESK_EMAIL, message.as_string())
        print("  -> Email sent successfully.")
        state["final_response"] = (
            "I could not find this answer in the available documents, so I have emailed your question to the Help Desk team. "
            "They will get back to you shortly."
        )
    except Exception as e:
        print(f"  -> Email FAILED to send: {e}")
        state["final_response"] = (
            "I could not find this answer in the available documents, and I was unable to email the Help Desk team due to an error. "
            "Please contact them directly."
        )

    state["escalated"] = True
    return state


# SECTION 10: BUILD AND COMPILE THE LANGGRAPH WORKFLOW
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_answer_node)
    graph.add_node("respond", respond_node)
    graph.add_node("send_email", send_email_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_conditional_edges(
        "generate",
        decide_next_step,
        {"respond": "respond", "send_email": "send_email"}
    )
    graph.add_edge("respond", END)
    graph.add_edge("send_email", END)

    return graph.compile()


# SECTION 11: MAIN INTERACTIVE LOOP
if __name__ == "__main__":
    app = build_graph()
    print("\n" + "=" * 70)
    print(f"LangGraph RAG Agent Ready ({GEMINI_MODEL} + {OLLAMA_CHAT_MODEL} fallback)! (Type 'exit' to quit)")
    print("=" * 70)

    while True:
        try:
            user_question = input("\nAsk a question: ").strip()
        except EOFError:
            print("\nExiting...")
            break

        if user_question.lower() in ["exit", "quit"]:
            print("Have a Great Day!")
            break

        if not user_question:
            continue

        initial_state: AgentState = {
            "question": user_question,
            "context": "",
            "answer": "",
            "final_response": "",
            "escalated": False
        }

        result = app.invoke(initial_state)
        print("\n" + "-" * 70)
        print(f"BOT: {result['final_response']}")
        print("-" * 70)
