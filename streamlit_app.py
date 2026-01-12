import streamlit as st
import requests

API = "http://localhost:8000"

st.title("RAG QA System")

question = st.text_input("Ask a question")

if st.button("Ask"):
    r = requests.post(f"{API}/ask", params={"question": question})
    st.json(r.json())

uploaded = st.file_uploader("Upload document")

if uploaded:
    files = {"file": uploaded.getvalue()}
    requests.post(f"{API}/ingest", files={"file": uploaded})
    st.success("Document uploaded")
