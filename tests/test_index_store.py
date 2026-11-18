import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from knowledge.diagnosis import cases as case_module
from knowledge.retrieval import index_store as store

CASES = case_module.generate_cases()
TRAIN, _, _ = case_module.split_cases(CASES)
TEXTS = [case_module.case_text(c) for c in TRAIN]
VERSION = case_module.DATA_VERSION


class IndexStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.dir = self.root / "index"

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_manifeste_complet(self):
        manifest = store.publish(self.dir, TEXTS, VERSION)
        for key in ("data_version", "documents", "fingerprint", "vectors_sha256", "bm25", "vector", "built_at"):
            self.assertIn(key, manifest)
        self.assertEqual(manifest["documents"], len(TEXTS))
        self.assertEqual(manifest["data_version"], VERSION)
        self.assertEqual(len(manifest["fingerprint"]), 64)

    def test_reconstruction_identique(self):
        _, a = store.build(TEXTS, VERSION)
        _, b = store.build(TEXTS, VERSION)
        self.assertEqual(a["fingerprint"], b["fingerprint"])
        self.assertEqual(a["vectors_sha256"], b["vectors_sha256"])

    def test_l_empreinte_change_avec_les_donnees_ou_la_version(self):
        _, base = store.build(TEXTS, VERSION)
        _, other_text = store.build(TEXTS[:-1], VERSION)
        _, other_version = store.build(TEXTS, "synthetic-v2")
        self.assertNotEqual(base["fingerprint"], other_text["fingerprint"])
        self.assertNotEqual(base["fingerprint"], other_version["fingerprint"])

    def test_publication_puis_chargement_donnent_les_memes_resultats(self):
        store.publish(self.dir, TEXTS, VERSION)
        loaded, manifest = store.load(self.dir)
        fresh, _ = store.build(TEXTS, VERSION)
        for query in ("fievre toux", "mal gorge", "nez coule eternuements"):
            self.assertEqual(loaded.search(query, 10), fresh.search(query, 10))
        self.assertEqual(manifest["documents"], len(TEXTS))

    def test_controle_de_coherence_sur_un_index_sain(self):
        store.publish(self.dir, TEXTS, VERSION)
        self.assertEqual(store.verify(self.dir), [])

    def test_vecteurs_modifies_detectes(self):
        store.publish(self.dir, TEXTS, VERSION)
        matrix = np.load(self.dir / store.VECTORS)
        matrix[0, 0] += 1.0
        np.save(self.dir / store.VECTORS, matrix)
        self.assertTrue(store.verify(self.dir))
        with self.assertRaises(store.IndexCorrupt):
            store.load(self.dir)

    def test_documents_modifies_detectes(self):
        store.publish(self.dir, TEXTS, VERSION)
        docs = json.loads((self.dir / store.DOCUMENTS).read_text(encoding="utf-8"))
        docs[0] = docs[0] + " intrus"
        (self.dir / store.DOCUMENTS).write_text(json.dumps(docs), encoding="utf-8")
        with self.assertRaises(store.IndexCorrupt):
            store.load(self.dir)

    def test_index_absent(self):
        self.assertEqual(store.verify(self.dir), ["index absent"])
        with self.assertRaises(store.IndexMissing):
            store.load(self.dir)

    def test_l_index_precedent_reste_en_service_si_le_controle_echoue(self):
        previous = store.publish(self.dir, TEXTS, VERSION)
        original_verify = store.verify
        store.verify = lambda path: ["anomalie simulée"]
        try:
            with self.assertRaises(store.IndexBuildError):
                store.publish(self.dir, TEXTS[:-5], "synthetic-v2")
        finally:
            store.verify = original_verify
        _, manifest = store.load(self.dir)
        self.assertEqual(manifest["fingerprint"], previous["fingerprint"])
        self.assertFalse((self.root / "index.tmp").exists())

    def test_remplacement_par_une_nouvelle_version(self):
        store.publish(self.dir, TEXTS, VERSION)
        new = store.publish(self.dir, TEXTS[:-5], "synthetic-v2")
        _, manifest = store.load(self.dir)
        self.assertEqual(manifest["fingerprint"], new["fingerprint"])
        self.assertEqual(manifest["documents"], len(TEXTS) - 5)

    def test_le_fichier_gitkeep_est_conserve_au_remplacement(self):
        self.dir.mkdir(parents=True)
        (self.dir / ".gitkeep").write_text("", encoding="utf-8")
        store.publish(self.dir, TEXTS, VERSION)
        self.assertTrue((self.dir / ".gitkeep").exists())
        store.publish(self.dir, TEXTS[:-1], "synthetic-v2")
        self.assertTrue((self.dir / ".gitkeep").exists())

    def test_load_or_build_utilise_l_index_publie(self):
        store.publish(self.dir, TEXTS, VERSION)
        _, _, source = store.load_or_build(TEXTS, VERSION, self.dir)
        self.assertEqual(source, "persisted")

    def test_load_or_build_reconstruit_si_absent_ou_different(self):
        _, _, source = store.load_or_build(TEXTS, VERSION, self.dir)
        self.assertEqual(source, "memory")
        store.publish(self.dir, TEXTS, VERSION)
        _, _, source = store.load_or_build(TEXTS, "synthetic-v2", self.dir)
        self.assertEqual(source, "memory")
        _, _, source = store.load_or_build(TEXTS[:-1], VERSION, self.dir)
        self.assertEqual(source, "memory")

    def test_load_or_build_ignore_un_index_corrompu(self):
        store.publish(self.dir, TEXTS, VERSION)
        (self.dir / store.VECTORS).write_bytes(b"pas un fichier numpy")
        _, _, source = store.load_or_build(TEXTS, VERSION, self.dir)
        self.assertEqual(source, "memory")


if __name__ == "__main__":
    unittest.main()