import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api import app, build_prompt
from chunk_embed import chunk_text
from parse import clean

client = TestClient(app)


def test_clean_cesures_et_espaces():
    brut = "Le développement pho-\ntovoltaïque   en   France.\n\n12\n\nDeuxième   paragraphe."
    nettoye = clean(brut)
    assert "photovoltaïque" in nettoye
    assert "   " not in nettoye
    assert "\n12\n" not in nettoye
    assert "Deuxième paragraphe." in nettoye


def test_clean_bruit_legifrance_et_vide():
    assert clean("") == ""
    assert clean("   \n\n  ") == ""
    brut = "Voir les versions\nDéplier/Replier\nArticle 1er de la loi."
    nettoye = clean(brut)
    assert "Voir les versions" not in nettoye
    assert "Déplier/Replier" not in nettoye
    assert "Article 1er de la loi." in nettoye


def test_chunk_text_taille_et_chevauchement():
    texte = "Phrase numéro un sur l'énergie solaire. " * 40
    chunks = chunk_text(texte, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert any(mot in chunks[0] for mot in chunks[1].split()[:3])


def test_chunk_text_cas_limites():
    assert chunk_text("") == []
    assert chunk_text("   ") == []
    court = "Texte court sans découpage."
    assert chunk_text(court, size=500, overlap=100) == [court]


def test_integrite_chunks_et_vecteurs():
    chunks_path = Path("data/chunks.json")
    vectors_path = Path("data/vectors.npy")
    assert chunks_path.exists(), "data/chunks.json manquant"
    assert vectors_path.exists(), "data/vectors.npy manquant"

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    vectors = np.load(vectors_path)

    assert len(chunks) == vectors.shape[0]
    assert vectors.shape[1] == 384
    assert not np.isnan(vectors).any()
    assert all(len(c["texte"]) <= 500 for c in chunks)


def test_build_prompt_format_citations():
    passages = [
        {"source": "doc_a.pdf", "page": 19, "texte": "Soutien de 7 676 M€."},
        {"source": "doc_b.html", "page": 0, "texte": "Parc éolien concentré dans deux régions."},
    ]
    prompt = build_prompt("Quel est le soutien ?", passages)
    assert "[1] (doc_a.pdf, p. 19)" in prompt
    assert "[2] (doc_b.html)" in prompt
    assert "Question : Quel est le soutien ?" in prompt


def test_api_stats():
    r = client.get("/stats")
    assert r.status_code == 200
    data = r.json()
    assert data["total_chunks"] == 7051
    assert data["embedding_model"] == "paraphrase-multilingual-MiniLM-L12-v2"


def test_api_search_pertinence():
    r = client.post(
        "/search",
        json={"question": "Quelles régions concentrent le parc éolien français ?", "k": 3},
    )
    assert r.status_code == 200
    results = r.json()
    assert len(results) == 3
    assert results[0]["score"] > 0.5
    assert "source" in results[0] and "texte" in results[0]


def test_api_search_validation_entree():
    r_empty = client.post("/search", json={"question": "", "k": 3})
    assert r_empty.status_code == 422

    r_bad_k = client.post("/search", json={"question": "éolien", "k": 50})
    assert r_bad_k.status_code == 422