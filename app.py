import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
from lecture import (
    create_segments,
    create_chunks,
    format_chunks,
    generate_notes,
    retrieve_context,
    generate_answer
)

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

st.title("Lecture Research Assistant")
st.caption("Use non-sensitive transcripts. AI requests send text to Groq.")

file = st.file_uploader("Upload a transcript", type=["txt"])

if file is not None:
    text = file.getvalue().decode("utf-8-sig")
    segments = create_segments(text)
    chunks = create_chunks(segments)
    search_chunks = format_chunks(chunks)

    st.success("Transcript Loaded!")
    st.write("Total chunks:", len(chunks))

    if st.session_state.get("transcript") != text:
        st.session_state.transcript = text
        st.session_state.notes = ""
        st.session_state.embeddings = None

    if st.button("Generate Notes") and search_chunks:
        st.session_state.notes = generate_notes(search_chunks, llm)

    if st.session_state.notes:
        st.markdown(st.session_state.notes)
        st.download_button(
            "Download Study Notes",
            data=st.session_state.notes,
            file_name="lecture_notes.md",
            mime="text/markdown"
        )

    st.subheader("Ask a question")
    query = st.text_input("Ask about the lecture")

    if st.button("Ask") and query.strip() and search_chunks:
        model = load_model()

        if st.session_state.get("embeddings") is None:
            st.session_state.embeddings = model.encode(search_chunks)

        embeddings = st.session_state.embeddings
        context = retrieve_context(query, search_chunks, embeddings, model)
        answer = generate_answer(query, context, llm)
        st.write(answer)