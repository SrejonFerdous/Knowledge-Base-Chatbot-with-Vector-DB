"""Chat interface. Run with: streamlit run app.py"""
import os

import streamlit as st

import config
from rag import BookChatbot, citation

st.set_page_config(page_title=f"{config.BOOK_TITLE} | প্রশ্নোত্তর", page_icon="📖")
st.title(f"📖 {config.BOOK_TITLE}")
st.caption(f"{config.BOOK_AUTHOR}, ১৯০২। প্রতিটি উত্তর শুধু এই বই থেকে, অধ্যায় ও পৃষ্ঠাসহ।")


@st.cache_resource(show_spinner="মডেল লোড হচ্ছে ...")
def get_bot() -> BookChatbot:
    return BookChatbot()


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("sources"):
            st.markdown("**সূত্র**")
            for label, url, text in message["sources"]:
                with st.expander(label):
                    st.write(text)
                    st.markdown(f"[উইকিসংকলনে পড়ুন]({url})")


if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
    st.error("GOOGLE_API_KEY পাওয়া যায়নি। .env ফাইলে কী বসিয়ে অ্যাপটি আবার চালু করুন।")
    st.stop()
if not config.INDEX_DIR.exists():
    st.error("ইনডেক্স পাওয়া যায়নি। আগে `python ingest.py` চালান।")
    st.stop()

with st.sidebar:
    st.subheader("নমুনা প্রশ্ন")
    samples = ["উমিচাঁদকে ঠকাতে ক্লাইভ কী কৌশল করেছিলেন?", "সিরাজদ্দৌলাকে কে হত্যা করে?",
               "পদ্মা সেতু কবে উদ্বোধন করা হয়?"]
    clicked = next((q for q in samples if st.button(q, width="stretch")), None)
    st.divider()
    st.caption(f"Embedding: {config.EMBEDDING_MODEL}\n\nLLM: {config.GEMINI_MODEL}")

st.session_state.setdefault("messages", [])
for message in st.session_state.messages:
    show(message)

question = st.chat_input("বইটি সম্পর্কে প্রশ্ন করুন") or clicked
if question:
    user = {"role": "user", "text": question}
    st.session_state.messages.append(user)
    show(user)
    try:
        bot = get_bot()
        with st.spinner("বইয়ে খোঁজা হচ্ছে ..."):
            answer = bot.ask(question)
    except Exception as error:  # show API/network problems instead of a stack trace
        st.error(f"উত্তর আনা যায়নি: {error}")
    else:
        reply = {"role": "assistant", "text": answer.text,
                 "sources": [(citation(d), d.metadata["url"], d.page_content) for d in answer.sources]}
        st.session_state.messages.append(reply)
        show(reply)
