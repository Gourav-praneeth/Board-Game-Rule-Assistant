"""
ingest.py

Loads the Catan rulebook (and optional FAQ/errata) PDFs, splits them into
chunks, embeds them, and persists a Chroma vector store to disk.

Run this once (or whenever the source PDFs change):
    python ingest.py

Design notes (things you should be ready to explain / tweak):
- We chunk with RecursiveCharacterTextSplitter using separators ordered from
  "biggest structural break" to "smallest", so it prefers splitting on
  section headers / paragraph breaks before falling back to mid-sentence
  splits. This matters a lot for rulebooks: splitting a rule away from its
  own exception clause is the #1 cause of wrong answers in naive RAG.
- chunk_overlap keeps a bit of context from the previous chunk so a split
  doesn't sever a sentence that started just before the boundary.
- Each chunk keeps metadata (source file, page number) so we can show
  citations later in query.py.
"""

import os
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"            # put your PDFs here
PERSIST_DIR = BASE_DIR / "chroma_db"    # vector store gets written here
RULEBOOK_PATH = DATA_DIR / "catan_base_rules_2020.pdf"
RULEBOOK_URL = (
    "https://www.catan.com/sites/default/files/2021-06/"
    "catan_base_rules_2020_200707.pdf"
)

# Order matters: try to split on bigger structural breaks first.
SEPARATORS = [
    "\n\n\n",   # big section breaks
    "\n\n",     # paragraph breaks
    "\n",       # line breaks
    ". ",       # sentence breaks (last resort)
    " ",
    "",
]


def load_pdfs(data_dir: Path):
    """Load every PDF in data_dir. Each page becomes one Document with
    metadata like {'source': 'catan_rulebook.pdf', 'page': 4}."""
    docs = []
    pdf_paths = sorted(data_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDFs found in {data_dir}/. Drop the Catan rulebook "
            f"(and FAQ/errata if you have it) there first."
        )
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        print(f"Loaded {len(pages)} pages from {pdf_path.name}")
        docs.extend(pages)
    return docs


def download_rulebook(destination: Path = RULEBOOK_PATH, url: str = RULEBOOK_URL):
    """Download Catan's publicly available official rulebook for deployment."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "CatanRulesAssistant/1.0"})
    with urlopen(request, timeout=60) as response, open(destination, "wb") as output:
        output.write(response.read())
    print(f"Downloaded official rulebook to {destination}")
    return destination


def chunk_documents(docs, chunk_size=800, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks "
          f"(chunk_size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def build_vector_store(chunks, persist_dir: Path):
    persist_dir.mkdir(parents=True, exist_ok=True)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    print(f"Persisted vector store to {persist_dir}/")
    return vector_store


def prepare_vector_store():
    """Create deployment assets when they are absent (for example on a Space)."""
    if (PERSIST_DIR / "chroma.sqlite3").exists():
        return PERSIST_DIR
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError(
            "Set OPENAI_API_KEY before building the vector store."
        )
    if not RULEBOOK_PATH.exists():
        download_rulebook()
    docs = load_pdfs(DATA_DIR)
    chunks = chunk_documents(docs)
    build_vector_store(chunks, PERSIST_DIR)
    return PERSIST_DIR


def main():
    prepare_vector_store()
    print("Done. You can now run query.py or app.py")


if __name__ == "__main__":
    main()
