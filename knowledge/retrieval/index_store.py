"""Index des cas du diagnostic : construction, publication, chargement et manifeste.

Le manifeste décrit l'index : version du jeu de cas, empreinte (SHA-256 des documents et des réglages),
nombre de documents, réglages BM25 et vectoriels, date de construction. Reconstruire depuis le même jeu de
cas donne la même empreinte. Une nouvelle version n'est publiée qu'après un contrôle de cohérence : en cas
d'anomalie, l'index précédent reste en service.
"""
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from knowledge.retrieval.search import HybridSearch
from knowledge.retrieval.text import tokenize

MANIFEST, DOCUMENTS, VECTORS = "manifest.json", "documents.json", "vectors.npy"


class IndexMissing(Exception):
    pass


class IndexCorrupt(Exception):
    pass


class IndexBuildError(Exception):
    """Contrôle de cohérence échoué : l'index précédent est conservé."""


def default_dir():
    return Path(os.environ.get("INDEX_DIR") or "var/index")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(texts, data_version, search):
    payload = {"data_version": data_version, "texts": list(texts),
               "bm25": {"k1": search.bm25.k1, "b": search.bm25.b},
               "dim": search.embedder.dim, "min_vector_score": search.min_vector_score}
    return _sha(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def vectors_hash(search):
    return _sha(np.ascontiguousarray(search.vectors.matrix, dtype="float32").tobytes())


def build(texts, data_version):
    """Construit l'index en mémoire et son manifeste."""
    search = HybridSearch().build(texts)
    manifest = {
        "data_version": data_version,
        "documents": len(texts),
        "fingerprint": fingerprint(texts, data_version, search),
        "vectors_sha256": vectors_hash(search),
        "bm25": {"k1": search.bm25.k1, "b": search.bm25.b},
        "vector": {"backend": search.vectors.backend, "dim": search.embedder.dim,
                   "min_score": search.min_vector_score},
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return search, manifest


def load(index_dir):
    """Charge un index publié. IndexMissing s'il n'existe pas, IndexCorrupt s'il est incohérent."""
    index_dir = Path(index_dir)
    if not all((index_dir / name).exists() for name in (MANIFEST, DOCUMENTS, VECTORS)):
        raise IndexMissing(str(index_dir))
    try:
        manifest = json.loads((index_dir / MANIFEST).read_text(encoding="utf-8"))
        texts = json.loads((index_dir / DOCUMENTS).read_text(encoding="utf-8"))
        matrix = np.load(index_dir / VECTORS)
    except Exception as e:
        raise IndexCorrupt("fichiers illisibles : %s" % type(e).__name__)
    search = HybridSearch()
    search.texts = texts
    search.bm25.build([tokenize(t) for t in texts])
    search.vectors.build(matrix)
    if len(texts) != manifest.get("documents") or matrix.shape[0] != len(texts):
        raise IndexCorrupt("nombre de documents incohérent")
    if vectors_hash(search) != manifest.get("vectors_sha256"):
        raise IndexCorrupt("vecteurs modifiés")
    if fingerprint(texts, manifest.get("data_version"), search) != manifest.get("fingerprint"):
        raise IndexCorrupt("empreinte incohérente")
    return search, manifest


def verify(index_dir):
    """Contrôle de cohérence : liste des anomalies (vide = index sain et identique à une reconstruction)."""
    try:
        search, manifest = load(index_dir)
    except IndexMissing:
        return ["index absent"]
    except IndexCorrupt as e:
        return [str(e)]
    problems = []
    _, fresh = build(search.texts, manifest["data_version"])
    if fresh["fingerprint"] != manifest["fingerprint"]:
        problems.append("empreinte différente d'une reconstruction")
    if fresh["vectors_sha256"] != manifest["vectors_sha256"]:
        problems.append("vecteurs différents d'une reconstruction")
    if search.texts and not search.search(search.texts[0], 5):
        problems.append("la recherche ne renvoie rien")
    return problems


def publish(index_dir, texts, data_version):
    """Construit, écrit dans un dossier temporaire, contrôle, puis remplace l'index publié.

    Si le contrôle échoue, IndexBuildError est levée et l'index précédent reste en place.
    """
    index_dir = Path(index_dir)
    search, manifest = build(texts, data_version)
    tmp = index_dir.parent / (index_dir.name + ".tmp")
    old = index_dir.parent / (index_dir.name + ".old")
    for leftover in (tmp, old):
        if leftover.exists():
            shutil.rmtree(leftover)
    tmp.mkdir(parents=True)
    (tmp / DOCUMENTS).write_text(json.dumps(list(texts), ensure_ascii=False), encoding="utf-8")
    np.save(tmp / VECTORS, search.vectors.matrix)
    (tmp / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    problems = verify(tmp)
    if problems:
        shutil.rmtree(tmp)
        raise IndexBuildError("; ".join(problems))
    if index_dir.exists():
        index_dir.rename(old)
    try:
        tmp.rename(index_dir)
    except Exception:
        if old.exists():
            old.rename(index_dir)
        raise
    if old.exists():
        keep = old / ".gitkeep"          # le dossier var/index est suivi par git grâce à ce fichier
        if keep.exists():
            shutil.copy(keep, index_dir / ".gitkeep")
        shutil.rmtree(old)
    return manifest


def load_or_build(texts, data_version, index_dir=None):
    """Index publié s'il correspond exactement aux cas actuels, sinon construit en mémoire.

    Retourne (recherche, manifeste, source) avec source = "persisted" ou "memory".
    """
    index_dir = Path(index_dir) if index_dir else default_dir()
    try:
        search, manifest = load(index_dir)
        if search.texts == list(texts) and manifest["data_version"] == data_version:
            return search, manifest, "persisted"
    except (IndexMissing, IndexCorrupt):
        pass
    search, manifest = build(texts, data_version)
    return search, manifest, "memory"