# Lecture Research Assistant

A generative AI application that converts timestamped lecture transcripts into organized study notes and answers questions using relevant lecture sections.

## Features
- Upload timestamped TXT transcripts
- Map-reduce summarization with timestamps
- Semantic search and grounded Q&A
- Download generated study notes
- Reuse embeddings for multiple questions

## Tech Stack
Python, Streamlit, LangChain, Groq, Sentence Transformers, scikit-learn

## How It Works
Transcript → Segments → Chunks → Study Notes

Question → Embedding → Cosine Similarity → Relevant Chunks → Answer with Timestamps

## Setup
1. Create and activate a Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file and set `GROQ_API_KEY` to your own API key.
4. Run `python -m streamlit run app.py`.

## Sample Transcript Format
00:00 | Introduction to data analytics.
00:15 | Data analytics helps us make informed decisions.

## Screenshots

### Study Notes Generation
![Study Notes](screenshots/demo_1.png)

### Lecture Question Answering
![Lecture Q&A](screenshots/demo_2.png)

## Privacy
Use non-sensitive text. Selected lecture text and summaries are sent to the Groq API.