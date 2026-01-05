import streamlit as st
from dotenv import load_dotenv
import os

from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

# --------------------
# Load env
# --------------------
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# --------------------
# Streamlit UI
# --------------------
st.set_page_config(page_title="Hospital AI", page_icon="🏥", layout="centered")
st.title("🏥 Hospital AI Assistant")
st.write("Ask about doctors, treatments, costs, schedules, and facilities.")

# --------------------
# Load Index (cached)
# --------------------
@st.cache_resource
def load_index():
    docs = SimpleDirectoryReader("data").load_data()
    index = VectorStoreIndex.from_documents(
        docs,
        embed_model=OpenAIEmbedding(model="text-embedding-3-small")
    )
    return index

index = load_index()

query_engine = index.as_query_engine(
    llm=OpenAI(model="gpt-4o-mini", temperature=0.0,max_token = 120)
)

# --------------------
# Initialize chat history
# --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------
# Display previous messages
# --------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --------------------
# Chat input
# --------------------
user_query = st.chat_input("Ask your question...")

if user_query:
    # Save user message
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = query_engine.query(user_query)
            answer = response.response
            st.markdown(answer)

    # Save assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
