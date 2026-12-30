"""Build the vector index: crawl -> clean -> chunk -> embed -> FAISS.

    python ingest.py             use the saved book text if present
    python ingest.py --refresh   download the book again
"""
import argparse
import re
import unicodedata
from bisect import bisect_right

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from crawler import load_book

# Break at paragraphs, then Bangla sentence ends (দাঁড়ি), then clauses, then words.
SEPARATORS = ["\n", "।", "?", "!", ";", ",", " ", ""]


def normalize(text: str) -> str:
    """Spelling normalisation used for embedding only; the shown text is untouched.

    The 1902 text doubles consonants after reph (সর্ব্বনাশ, আলিবর্দ্দী) where a
    modern reader types সর্বনাশ, আলিবর্দী. Both are mapped to the modern form.
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[\u200b-\u200d\ufeff]", "", text)
    text = text.replace("\u09f0", "র")  # Assamese ra, a typo in the source
    text = re.sub(r"(?<=[\u0980-\u09ff])- (?=[\u0980-\u09ff])", "", text)  # word split across lines
    text = re.sub(r"র্([ক-হ])্\1", r"র্\1", text)
    for pair, single in (("র্দ্ধ", "র্ধ"), ("র্ত্থ", "র্থ"), ("র্চ্ছ", "র্ছ"), ("র্ব্ভ", "র্ভ")):
        text = text.replace(pair, single)
    return re.sub(r"\s+", " ", text).strip()


class BanglaEmbeddings(Embeddings):
    """Multilingual sentence-transformer with Bangla normalisation."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        import torch
        from langchain_huggingface import HuggingFaceEmbeddings

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 8},
        )
        # Limit the padding length: chunks are far shorter than bge-m3's 8192 tokens.
        self.model._client.max_seq_length = min(self.model._client.max_seq_length, 1024)
        # E5 models are trained with these prefixes; bge-m3 needs none.
        e5 = "e5" in model_name.lower()
        self.doc_prefix, self.query_prefix = ("passage: ", "query: ") if e5 else ("", "")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.embed_documents([self.doc_prefix + normalize(t) for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.model.embed_query(self.query_prefix + normalize(text))


def page_range(pages: list, start: int, end: int) -> str:
    """Printed page number(s) covering text[start:end]."""
    if not pages:
        return ""
    offsets = [offset for offset, _ in pages]
    first = pages[max(bisect_right(offsets, start) - 1, 0)][1]
    last = pages[max(bisect_right(offsets, end - 1) - 1, 0)][1]
    return first if first == last else f"{first}–{last}"


def make_chunks(book: dict, size: int = config.CHUNK_SIZE,
                overlap: int = config.CHUNK_OVERLAP) -> list[Document]:
    """Split each chapter separately, so a chunk never mixes two chapters."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS,
        keep_separator="end", add_start_index=True)
    chunks = []
    for chapter in book["chapters"]:
        meta = {"chapter": chapter["title"], "number": chapter["number"], "url": chapter["url"]}
        for doc in splitter.create_documents([chapter["text"]]):
            start = doc.metadata["start_index"]
            pages = page_range(chapter["pages"], start, start + len(doc.page_content))
            chunks.append(Document(doc.page_content, metadata={**meta, "pages": pages, "start": start}))
        # Long Bangla footnotes carry real content; short ones only name an English source.
        for note in chapter["footnotes"]:
            if len(re.findall("[\u0980-\u09ff]", note)) > 100:
                for doc in splitter.create_documents([note]):
                    chunks.append(Document(doc.page_content,
                                           metadata={**meta, "pages": "পাদটীকা", "start": -1}))
    return chunks


def build_index(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    # Vectors are normalised, so inner product is cosine similarity.
    return FAISS.from_documents(chunks, embeddings,
                                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="download the book again")
    args = parser.parse_args()

    print("1/3 Loading the book ...")
    book = load_book(refresh=args.refresh)
    characters = sum(len(c["text"]) for c in book["chapters"])
    print(f"    {len(book['chapters'])} chapters, {characters:,} characters")

    chunks = make_chunks(book)
    print(f"2/3 {len(chunks)} chunks (size {config.CHUNK_SIZE}, overlap {config.CHUNK_OVERLAP})")

    print(f"3/3 Embedding with {config.EMBEDDING_MODEL} ...")
    build_index(chunks, BanglaEmbeddings()).save_local(str(config.INDEX_DIR))
    print(f"Done. Index saved to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
