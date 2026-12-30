# সিরাজদ্দৌলা: Bangla book chatbot

A chatbot that answers questions about one Bangla history book. Every answer comes from the book and cites the chapter and printed page. If the book has no answer, the bot says so.

**Book:** [সিরাজদ্দৌলা, অক্ষয়কুমার মৈত্রেয় (১৯০২)](https://bn.wikisource.org/wiki/সিরাজদ্দৌলা_(অক্ষয়কুমার_মৈত্রেয়,_১৯০২)) on Bengali Wikisource: a preface and 29 chapters, 408 pages.

**Demo video:** [Watch on Google Drive](https://drive.google.com/file/d/1pNOezyPBbRNhYNL9x9er79oJqyX1oJxa/view?usp=sharing)

## How to run

You need Python 3.12 (the version this was tested with), about 5 GB of free disk space and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Linux/macOS: cp .env.example .env
```

Put your key in `.env`, then:

```bash
python ingest.py                # build the index; the first run downloads the 2.3 GB embedding model
streamlit run app.py            # open the chat
```

The crawled text is saved in `data/book.json`, so `ingest.py` does not need to download the book. To crawl it again, run `python ingest.py --refresh`. This takes a few minutes because Wikisource limits request speed.

An NVIDIA GPU is used if PyTorch can see one. On Windows, `pip` installs the CPU version, which works but builds the index more slowly. For the GPU version, first run `pip install torch --index-url https://download.pytorch.org/whl/cu126`.

## How it works

1. **Crawl** (`crawler.py`): reads the contents page, follows the links to all 29 chapter subpages, and takes the preface from the main page. Page headers and reference marks are removed, and printed page numbers are kept for citations.
2. **Chunk and embed** (`ingest.py`): splits each chapter, embeds the chunks and saves them in FAISS.
3. **Retrieve** (`rag.py`): a LangChain retriever returns the 6 closest chunks by meaning, plus up to 3 chunks that match the question's exact words (BM25).
4. **Answer** (`rag.py`): Gemini answers only from those chunks and lists the ones it used.
5. **Chat** (`app.py`): Streamlit shows the answer, its citations and the original passages.

**Citations and missing answers.** The LLM returns whether the question is answerable, the answer, and passage numbers. The code builds the citation from the stored chapter and page, so the LLM cannot invent one. If the LLM says there is no answer, or cites no retrieved passage, the user sees "দুঃখিত, এই প্রশ্নের উত্তর বইটিতে পাওয়া যায়নি।"

## Embedding model: `BAAI/bge-m3`

- It is multilingual and supports Bangla. An English-only model does not.
- It scored better on this book than `multilingual-e5-small` (results below).
- It is free and runs locally. It was tested on a 4 GB GPU.

## Chunking: 800 characters, 150 overlap

- 800 characters is a paragraph or so: enough context to answer from, and small enough for a precise page citation.
- The 150-character overlap keeps a sentence at a boundary from losing its context.
- Splits fall at paragraphs first, then at the Bangla full stop (।), then at smaller breaks. A chunk never crosses two chapters.
- Before embedding, 1902 spellings are mapped to modern ones (সর্ব্বনাশ → সর্বনাশ), so modern questions match. The displayed text stays as printed.
- Long Bangla footnotes are indexed too. Short ones that only name a source are skipped.

## Bonus: comparing models and chunk sizes

There are 26 questions: the 8 answerable test questions and 18 more in `data/retrieval_questions.json`. A hit means a retrieved chunk contains the evidence phrase from the book. This table uses embeddings only.

| Embedding model | Chunk/overlap | Hit@1 | Hit@3 | Hit@6 | MRR |
|---|---|---|---|---|---|
| **bge-m3** | **800/150** | **65%** | **73%** | **92% (24/26)** | **0.74** |
| bge-m3 | 400/80 | 46% | 73% | 88% (23/26) | 0.61 |
| multilingual-e5-small | 800/150 | 50% | 73% | 85% (22/26) | 0.64 |
| multilingual-e5-small | 400/80 | 38% | 69% | 77% (20/26) | 0.54 |

With the keyword matches added, the app's retriever finds 25/26. Keyword search was added after seeing that embeddings missed the rare word চৌথ, so that gain was measured on the same questions that prompted it. The set is small, so differences of one or two questions mean little. Larger chunks also hold more text at the same k, which favours them.

```bash
python evaluate.py retrieval    # the table above
python evaluate.py app          # hit rate of the app's retriever
```

## 10 test questions

The questions, expected answers and expected sources are in [`test_questions.txt`](test_questions.txt). The evaluation script reads the same questions from [`data/test_questions.json`](data/test_questions.json). Two of them have no answer in the book. In the last run, all 10 passed an automatic check that the bot correctly answered or declined, and that it cited a passage containing the evidence. The bot's answers are in [`data/answer_results.md`](data/answer_results.md).

```bash
python evaluate.py answers      # run them again (uses the Gemini API)
python -m pytest                # offline unit tests
```

## Limitations

- Each question is answered on its own; the bot does not remember earlier ones.
- One of the 26 retrieval questions is still missed: who was with Siraj when he fled.
- The original misprints the 28th chapter's number as অষ্টাদশ (18th). Citations use the corrected অষ্টাবিংশ.
- Answers depend on Gemini and can vary slightly between runs.

The book is in the public domain and its text comes from Bengali Wikisource.
