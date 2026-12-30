from sklearn.metrics.pairwise import cosine_similarity

def create_segments(transcript_text):
    segments= []

    for line in transcript_text.splitlines():
        if not line.strip():
            continue

        timestamp, text = line.split("|", 1)
        segments.append({
            "TimeStamp": timestamp.strip(),
            "text": text.strip()
        })

    return segments

def create_chunks(segments, chunk_size=4):
    chunks = []

    for start in range(0, len(segments), chunk_size):
        chunk = segments[start: start + chunk_size]

        chunks.append(chunk)

    return chunks

def format_chunks(chunks):
    search_chunks=[]

    for chunk in chunks:
        chunk_text = ""

        for segment in chunk:
            chunk_text += f"{segment['TimeStamp']} : {segment['text']}\n"

        search_chunks.append(chunk_text)

    return search_chunks


def generate_notes(search_chunks, llm):
    summaries = []

    for chunk_text in search_chunks:
        prompt = f"""
        Summarize this section into simple notes.
        Preserve timestamps.
        Use only this text:
        {chunk_text}
        """
        response = llm.invoke(prompt)
        summaries.append(response.content)

    combined = "\n\n".join(summaries)

    final_prompt = f"""
    Combine these summaries into organized notes.
    Remove repetition and preserve timestamps.
    Use only these summaries:
    {combined}
    """
    return llm.invoke(final_prompt).content

def retrieve_context(query, search_chunks, embeddings, model):
    query_embedding = model.encode([query])
    scores = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = scores.argsort()[::-1][:2]

    context = ""

    for i in top_indices:
        context += search_chunks[i] + "\n\n"

    return context

def generate_answer(query, context, llm):
    prompt = f"""
    Answer the only the lecture context.
    Mention the relevant timestamp.
    If the answer is missing, say you dont't know.

    Context: {context}
    Question: {query}
    """

    return llm.invoke(prompt).content


