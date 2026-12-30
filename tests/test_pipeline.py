"""Offline tests: no network, model download or API key needed."""
import json
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from crawler import load_book, parse_page
from ingest import make_chunks, normalize, page_range
from rag import NOT_FOUND, BookChatbot, ModelAnswer, citation


@pytest.fixture(scope="module")
def book():
    return load_book()


def test_whole_book_was_crawled(book):
    assert len(book["chapters"]) == 30  # preface + 29 subpages
    digits = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    printed = [int(n.translate(digits)) for c in book["chapters"][1:] for _, n in c["pages"]]
    assert printed == list(range(1, 409))  # every printed page, in order


def test_page_header_and_footnotes_are_removed():
    html = ('<div class="mw-parser-output"><div id="headertemplate">HEADER</div><p>'
            '<span class="pagenum" data-page-index="5" data-page-number="৯"></span>প্রথম'
            '<sup class="reference">[১]</sup> <span class="pagenum" data-page-index="6" '
            'data-page-number="১০"></span>দ্বিতীয়</p><ol class="references"><li>'
            '<span class="reference-text">টীকা</span></li></ol></div>')
    page = parse_page(html)
    assert "HEADER" not in page["text"] and "[১]" not in page["text"]
    assert page["footnotes"] == ["টীকা"]
    assert [n for _, n in page["pages"]] == ["৯", "১০"]


def test_old_spelling_matches_modern_spelling():
    assert normalize("আলিবর্দ্দী সর্ব্বনাশ বৰ্গী") == normalize("আলিবর্দী সর্বনাশ বর্গী")


def test_chunks_keep_size_and_page(book):
    chunks = make_chunks(book, 800, 150)
    assert max(len(c.page_content) for c in chunks) <= 800
    assert {c.metadata["chapter"] for c in chunks} == {c["title"] for c in book["chapters"]}
    assert page_range([[0, "৯"], [100, "১০"]], 50, 150) == "৯–১০"
    assert page_range([[0, "৯"], [100, "১০"]], 50, 100) == "৯"


def test_question_files_quote_the_book(book):
    text = "\n".join(c["text"] for c in book["chapters"])
    questions = json.loads((config.ROOT / "data/test_questions.json").read_text("utf-8"))
    extra = json.loads((config.ROOT / "data/retrieval_questions.json").read_text("utf-8"))
    assert len(questions) == 10 and any(not q["in_book"] for q in questions)
    for q in questions + extra:
        assert all(phrase in text for phrase in q.get("evidence", []))


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: self.reply)


DOC = Document("অনুচ্ছেদ", metadata={"chapter": "বাল্য-লীলা", "number": "দ্বিতীয় পরিচ্ছেদ",
                                    "url": "u", "pages": "১২"})


@pytest.mark.parametrize("reply, found", [
    (ModelAnswer(answerable=True, answer="উত্তর", sources=[1]), True),
    (ModelAnswer(answerable=False, answer="", sources=[]), False),
    (ModelAnswer(answerable=True, answer="উত্তর", sources=[]), False),   # no citation
    (ModelAnswer(answerable=True, answer="উত্তর", sources=[7]), False),  # invented citation
])
def test_answers_need_a_real_citation(reply, found):
    answer = BookChatbot(RunnableLambda(lambda q: [DOC]), FakeLLM(reply)).ask("প্রশ্ন")
    assert answer.found is found
    assert (answer.text == NOT_FOUND) is not found


def test_citation_format():
    assert citation(DOC) == "দ্বিতীয় পরিচ্ছেদ, “বাল্য-লীলা”, পৃ. ১২"
