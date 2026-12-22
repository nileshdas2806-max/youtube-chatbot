import os
import re
import time
from operator import itemgetter
from urllib.parse import urlparse, parse_qs

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


# ---------- helpers ----------
def extract_video_id(url: str):
    url = url.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")
    video_id = None

    if host == "youtu.be":
        video_id = parsed.path.lstrip("/").split("/")[0]
    elif host in ("youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            if len(parts) >= 2 and parts[0] in ("embed", "shorts", "live"):
                video_id = parts[1]

    if video_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        return video_id
    return None

def embed_in_batches(chunks, embeddings, batch_size=80, pause=62):
    store = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        if store is None:
            store = FAISS.from_documents(batch, embeddings)
        else:
            store.add_documents(batch)
        if i + batch_size < len(chunks):
            time.sleep(pause)   # let the per-minute quota reset
    return store

@st.cache_data(show_spinner=False)
def list_languages(video_id: str):
    """Return [(language_code, language_name), ...] for the video's captions."""
    return [(t.language_code, t.language) for t in YouTubeTranscriptApi().list(video_id)]

def fetch_transcript(video_id: str, language_code: str) -> str:
    fetched = YouTubeTranscriptApi().fetch(video_id, languages=[language_code])
    return " ".join(snippet.text for snippet in fetched)

def build_chain(transcript: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    vector_store = embed_in_batches(chunks, embeddings)    
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
    prompt = PromptTemplate(
        template="""
          You are a helpful assistant.
          Answer ONLY from the provided transcript context and the chat history.
          If the context is insufficient, just say you don't know.
          Answer in the same language as the user's question.

          Chat history:
          {history}

          Transcript context:
          {context}

          Question: {question}
        """,
        input_variables=["context", "question", "history"],
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    parallel_chain = RunnableParallel(
        {
            "context": itemgetter("question") | retriever | RunnableLambda(format_docs),
            "question": itemgetter("question"),
            "history": itemgetter("history"),
        }
    )
    return parallel_chain | prompt | llm | StrOutputParser()

# ---------- UI ----------
st.set_page_config(page_title="YouTube Chatbot", page_icon="🎬")
st.title("🎬 YouTube Video Chatbot")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY not found.")
    st.stop()

with st.sidebar:
    st.header("Video")
    url = st.text_input("YouTube URL")

    if url:
        video_id = extract_video_id(url)
        if not video_id:
            st.error("Couldn't find a valid video ID in that link.")
            st.stop()

        try:
            languages = list_languages(video_id)
        except TranscriptsDisabled:
            st.error("No captions available for this video.")
            st.stop()
        except Exception as e:
            st.error(f"Could not fetch captions: {e}")
            st.stop()

        options = {f"{name} ({code})": code for code, name in languages}
        label = st.selectbox("Caption language", list(options))

        if st.button("Load video", type="primary"):
            with st.spinner("Reading transcript and building index..."):
                try:
                    transcript = fetch_transcript(video_id, options[label])
                    st.session_state.chain = build_chain(transcript)
                except Exception as e:
                    st.error(f"Something went wrong: {e}")
                    st.stop()
            st.session_state.video_id = video_id
            st.session_state.messages = []

    if "video_id" in st.session_state:
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

if "chain" not in st.session_state:
    st.info("Paste a YouTube link in the sidebar, pick the caption language, and click **Load video**.")
    st.stop()

# show past messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# new question
if question := st.chat_input("Ask something about the video"):
    history = "\n".join(
        f"{m['role']}: {m['content']}" for m in st.session_state.messages[-6:]
    )
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = st.session_state.chain.invoke(
                    {"question": question, "history": history}
                )
            except Exception as e:
                answer = f"Error: {e}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})