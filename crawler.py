"""Download every chapter subpage of the book from Bengali Wikisource."""
import hashlib
import json
import re
import time
import unicodedata
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

import config

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "bn-book-rag/1.0 (educational project)"
# Private-use characters mark where each printed page starts inside the text.
PAGE_MARK = re.compile("\ue000(.*?)\ue001")
DROP = (
    "style, script, table, .wikisource-header-template, #headertemplate, #subheader, "
    ".ws-noexport:not(.pagenum-inner), sup.reference, .mw-cite-backlink, .mw-editsection"
)


def fetch_html(title: str, refresh: bool = False) -> str:
    """Fetch one page. Pages are cached on disk, so an interrupted crawl resumes."""
    cached = config.HTML_CACHE / (hashlib.md5(title.encode()).hexdigest() + ".html")
    if cached.exists() and not refresh:
        return cached.read_text(encoding="utf-8")
    params = {"action": "parse", "page": title, "prop": "text",
              "format": "json", "formatversion": 2}
    for attempt in range(6):
        response = SESSION.get(config.API_URL, params=params, timeout=60)
        if response.status_code not in (429, 503):
            break
        wait = response.headers.get("Retry-After", "")
        time.sleep(int(wait) if wait.isdigit() else 2 ** attempt)
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError(f"{title}: {data['error']['info']}")
    config.HTML_CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(data["parse"]["text"], encoding="utf-8")
    return data["parse"]["text"]


def chapter_titles(main_html: str) -> list[str]:
    """Subpage titles, in reading order, from the links in the table of contents."""
    prefix = config.BOOK_PAGE + "/"
    links = BeautifulSoup(main_html, "html.parser").select("a[title]")
    titles = [a["title"] for a in links if a["title"].startswith(prefix)]
    return list(dict.fromkeys(titles))


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[\u200b\ufeff\u00ad]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r" *\n[\s]*", "\n", text).strip()


def parse_page(html: str, scan_pages: range | None = None) -> dict:
    """Return the text, the offset at which each printed page starts, and footnotes."""
    soup = BeautifulSoup(html, "html.parser")
    for mark in soup.select("span.pagenum"):
        scan = int(mark.get("data-page-index", "0"))
        mark.replace_with(f"\ue000{scan}|{mark.get('data-page-number', '')}\ue001")
    for node in soup.select(DROP):
        node.decompose()

    footnotes = [clean(PAGE_MARK.sub("", n.get_text())) for n in soup.select(".reference-text")]
    for node in soup.select("ol.references, .reflist"):
        node.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "div", "li", "dd"]):
        block.append("\n")

    raw = clean(soup.get_text())
    text, pages = "", []
    parts = PAGE_MARK.split(raw)  # [before, mark, text, mark, text, ...]
    if scan_pages is None:
        text = parts[0]
    for mark, body in zip(parts[1::2], parts[2::2]):
        scan, number = mark.split("|")
        if scan_pages is not None and int(scan) not in scan_pages:
            continue
        pages.append([len(text), number])
        text += body
    return {"text": text, "pages": pages, "footnotes": footnotes}


def crawl(refresh: bool = False) -> dict:
    main_html = fetch_html(config.BOOK_PAGE, refresh)
    titles = chapter_titles(main_html)
    if not titles:
        raise RuntimeError("No chapter subpages found on the book's main page.")
    # One request at a time: Wikisource answers parallel requests with HTTP 429.
    pages = []
    for i, title in enumerate(titles, 1):
        print(f"  [{i}/{len(titles)}] {title.split('/', 1)[1]}", flush=True)
        pages.append(fetch_html(title, refresh))

    def entry(title: str, page: str, parsed: dict) -> dict:
        match = re.search(r"^(.{2,20}? পরিচ্ছেদ)", parsed["text"], flags=re.M)
        number = config.NUMBER_FIXES.get(title, match.group(1) if match else "")
        url = "https://bn.wikisource.org/wiki/" + quote(page.replace(" ", "_"))
        return {"title": title, "number": number, "url": url, **parsed}

    front = config.FRONT_MATTER
    chapters = [entry(front["title"], config.BOOK_PAGE, parse_page(main_html, front["scan_pages"]))]
    for title, html in zip(titles, pages):
        chapters.append(entry(title.split("/", 1)[1], title, parse_page(html)))
    empty = [c["title"] for c in chapters if len(c["text"]) < 500]
    if empty:
        raise RuntimeError(f"Chapters with almost no text: {empty}")
    return {"title": config.BOOK_TITLE, "author": config.BOOK_AUTHOR, "chapters": chapters}


def load_book(refresh: bool = False) -> dict:
    """Crawl once, then reuse the saved copy."""
    if refresh or not config.BOOK_JSON.exists():
        book = crawl(refresh)
        config.BOOK_JSON.parent.mkdir(exist_ok=True)
        config.BOOK_JSON.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")
    return json.loads(config.BOOK_JSON.read_text(encoding="utf-8"))
