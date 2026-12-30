from pathlib import Path
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from lecture import create_segments, create_chunks, format_chunks
from lecture import generate_notes, retrieve_context, generate_answer

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

path = Path(__file__).parent/"transcript.txt"

segments = create_segments(path.read_text(encoding='utf-8'))

chunks = create_chunks(segments)

search_chunks = format_chunks(chunks)

notes = generate_notes(search_chunks, llm)

final_response = llm.invoke(notes)

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(search_chunks)


while True:
    query = input("Ask a question(or exit): ")

    if query.lower() == "exit":
        break

    if not query.strip():
        continue

    context = retrieve_context(query, search_chunks, embeddings, model)

    answer = generate_answer(query, context, llm)

    print(answer)



