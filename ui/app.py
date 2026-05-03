"""
ui/app.py — Streamlit chat UI for the PDF QA Bot.
"""

import streamlit as st
import requests
import time

API_URL = API_URL = "https://undercook-overall-sessions.ngrok-free.dev"
st.set_page_config(
    page_title="PDF QA Bot",
    page_icon="📄",
    layout="centered",
)

st.title("📄 PDF QA Bot")
st.caption("Upload a PDF and ask questions about it — powered by local LLM via Ollama.")

# ── Sidebar: Upload PDF ──────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded_file:
        if st.button("Ingest PDF"):
            with st.spinner("Ingesting..."):
                response = requests.post(
                    f"{API_URL}/ingest",
                    files={"file": (uploaded_file.name, uploaded_file, "application/pdf")},
                )
            if response.status_code == 200:
                st.success(f"✅ {uploaded_file.name} ingested!")
            else:
                st.error(f"❌ Error: {response.text}")

    st.divider()
    top_k = st.slider("Chunks to retrieve", min_value=1, max_value=10, value=5)
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ── Chat history ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────────
if query := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                t0 = time.time()
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"query": query, "top_k": top_k},
                    timeout=300,
                )
                elapsed = time.time() - t0

                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    st.markdown(answer)
                    st.caption(
                        f"⏱ retrieve={data['t_retrieve']:.2f}s  "
                        f"generate={data['t_generate']:.2f}s  "
                        f"total={elapsed:.2f}s  "
                        f"| model: {data['model']}  "
                        f"| chunks used: {data['chunks_used']}"
                    )
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    err = response.json().get("detail", response.text)
                    st.error(f"❌ {err}")
                    st.session_state.messages.append({"role": "assistant", "content": f"Error: {err}"})

            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Make sure the FastAPI server is running on port 8000.")
            except Exception as e:
                st.error(f"❌ Unexpected error: {e}")