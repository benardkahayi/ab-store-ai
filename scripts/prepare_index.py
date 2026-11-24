"""Run at container start: rebuild the search index only if the knowledge base changed.

The index lives on the persistent volume (VECTOR_STORE_DIR). A fingerprint of
knowledge_base/ is saved next to it, so ordinary restarts skip indexing and do
not spend EURI embedding calls; a deploy with edited Markdown files re-indexes.
"""

import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.vector_store import VECTOR_STORE_DIR  # noqa: E402

KNOWLEDGE_BASE = PROJECT_ROOT / "knowledge_base"
FINGERPRINT_FILE = ".knowledge_base.sha256"


def knowledge_base_fingerprint(kb_dir: Path = KNOWLEDGE_BASE) -> str:
    digest = hashlib.sha256()
    for path in sorted(kb_dir.rglob("*.md")):
        digest.update(path.relative_to(kb_dir).as_posix().encode())
        # Ignore line-ending differences between Windows and Linux checkouts.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def needs_rebuild(store_dir: Path, fingerprint: str) -> bool:
    marker = store_dir / FINGERPRINT_FILE
    if not (store_dir / "chroma.sqlite3").exists() or not marker.exists():
        return True
    return marker.read_text().strip() != fingerprint


def main() -> None:
    store_dir = Path(VECTOR_STORE_DIR)
    fingerprint = knowledge_base_fingerprint()
    if not needs_rebuild(store_dir, fingerprint):
        print("Knowledge base unchanged; using existing index.", flush=True)
        return

    print("Knowledge base changed or no index yet; indexing...", flush=True)
    from scripts.index_knowledge_base import main as build_index

    build_index()
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / FINGERPRINT_FILE).write_text(fingerprint)


if __name__ == "__main__":
    main()
