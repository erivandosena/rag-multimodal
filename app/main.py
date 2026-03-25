import streamlit as st

from rag_livro.chat import answer_question

st.set_page_config(page_title="Chat de Documentos", layout="wide")
st.title("Chat de Documentos")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Pergunte algo sobre os documentos")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Consultando páginas"):
            result = answer_question(question)
            answer = result["answer"]
            pages = result["pages"]
            mode = result["answer_mode"]

            footer = f"\n\nModo de resposta: {mode}"
            if pages:
                footer += f"\n\nPáginas recuperadas: {', '.join(str(p) for p in pages)}"

            full_answer = f"{answer}{footer}"
            st.markdown(full_answer)

    st.session_state.messages.append({"role": "assistant", "content": full_answer})