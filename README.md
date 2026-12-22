# 🎬 YouTube Video Chatbot

Chat with any YouTube video. Paste a link, pick the caption language, and ask questions about what is said in the video. Answers come only from the video's transcript, so the bot doesn't make things up.

Built with **LangChain**, **Google Gemini**, **FAISS**, and **Streamlit**.

<!-- Add a screenshot of the app here:
![App screenshot](screenshot.png)
-->

## ✨ Features

- Paste any YouTube URL (`watch`, `youtu.be`, `shorts`, `embed`, or just the video ID)
- Choose from the caption languages the video actually has
- Ask questions in any language, and the bot replies in the language you use
- Remembers recent messages, so follow-ups like "explain that more simply" work
- Clear error messages for invalid links, missing captions, or API problems

## 🧠 How it works

This project uses **Retrieval-Augmented Generation (RAG)**:

1. **Fetch:** download the video's transcript with `youtube-transcript-api`
2. **Split:** break it into overlapping chunks (1000 characters, 200 overlap)
3. **Embed and store:** turn each chunk into a vector with Gemini embeddings and save it in a FAISS index
4. **Retrieve:** for each question, find the 4 most similar chunks
5. **Generate:** send those chunks, the chat history, and the question to Gemini, which answers using only that context

```
YouTube URL → Transcript → Chunks → Embeddings → FAISS
                                                   ↓
              Question → Retriever → Top 4 chunks → Gemini → Answer
```

## 🛠️ Tech stack

| Part | Tool |
|------|------|
| UI | Streamlit |
| Orchestration | LangChain |
| LLM and embeddings | Google Gemini (`langchain-google-genai`) |
| Vector store | FAISS |
| Transcripts | `youtube-transcript-api` |

## 🚀 Getting started

### 1. Clone the repo

```bash
[git clone https://github.com/nileshdas2806-max/youtube-chatbot.git]
cd youtube-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

- **Windows (PowerShell):** `venv\Scripts\activate`
  (if scripts are blocked, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once)
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key

Get a free key from [Google AI Studio](https://aistudio.google.com/) (**Get API key**). Then copy `.env.example` to `.env` and paste your key:

```
GOOGLE_API_KEY=your-key-here
```

> ⚠️ Never commit your `.env` file. It is already listed in `.gitignore`.

### 5. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## ⚙️ Configuration

You can change the models without editing the code by adding these to `.env`:

| Variable | Default | Purpose |
|----------|---------|---------|
| `GOOGLE_API_KEY` | none (required) | Your Gemini API key |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Model that writes the answers |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Model that creates embeddings |

## 📁 Project structure

```
youtube-chatbot/
├── app.py             # Streamlit app (UI + RAG pipeline)
├── requirements.txt   # Python dependencies
├── .env.example       # Template for your API key
├── .gitignore
└── README.md
```

## ⚠️ Limitations

- Only works for videos that have captions (manual or auto-generated)
- YouTube may temporarily block transcript requests from cloud servers or after many rapid requests
- Answers are limited to what is said in the video, not what is shown on screen
