import json
import re
import time
from pathlib import Path

import httpx

API_URL = "http://127.0.0.1:8000/chat"
OUTPUT_PATH = Path("data/eval_results.json")

BENCHMARK = [
    {
        "id": "Q1",
        "question": "Quelle est la part des énergies renouvelables dans la consommation d'énergie primaire en France selon les données provisoires 2025 du SDES ?",
        "expected_sources": ["sdes_enr_edition_2026.html"],
        "out_of_corpus": False,
    },
    {
        "id": "Q2",
        "question": "Quels sont les objectifs 2030 de part d'énergies renouvelables par usage (électricité, chaleur et froid, transports) en France ?",
        "expected_sources": ["sdes_enr_edition_2026.html", "ecologie_synthese_ppe.pdf"],
        "out_of_corpus": False,
    },
    {
        "id": "Q3",
        "question": "Quelles sont les deux principales filières d'énergies renouvelables en France en consommation d'énergie primaire ?",
        "expected_sources": ["sdes_enr_edition_2026.html"],
        "out_of_corpus": False,
    },
    {
        "id": "Q4",
        "question": "Quel est le montant annuel du soutien de l'État à la production d'énergie en 2025 selon la Cour des comptes ?",
        "expected_sources": ["cour_comptes_soutiens_energie_2026.pdf"],
        "out_of_corpus": False,
    },
    {
        "id": "Q5",
        "question": "Comment ont évolué les coûts de production du photovoltaïque et de l'éolien terrestre sur dix ans selon l'ADEME ?",
        "expected_sources": ["ademe_couts_enr_2025.pdf"],
        "out_of_corpus": False,
    },
    {
        "id": "Q6",
        "question": "Quelles sont les deux régions qui concentrent la moitié du parc éolien français ?",
        "expected_sources": ["wiki_eolien_france.html"],
        "out_of_corpus": False,
    },
    {
        "id": "Q7",
        "question": "Quels sont les quatre principaux volets d'action de la loi APER du 10 mars 2023 ?",
        "expected_sources": ["hal_enr_en_proces_2025.pdf", "loi_aper_synthese.txt"],
        "out_of_corpus": False,
    },
    {
        "id": "Q8",
        "question": "Quel pourcentage des installations géothermiques françaises est concentré en Île-de-France ?",
        "expected_sources": ["wiki_geothermie_france.html"],
        "out_of_corpus": False,
    },
    {
        "id": "Q9",
        "question": "Quelle est la composition principale du biogaz issu de la méthanisation ?",
        "expected_sources": ["biogaz_wiki.txt"],
        "out_of_corpus": False,
    },
    {
        "id": "Q10",
        "question": "Quel est le rendement énergétique moyen d'une cheminée à foyer ouvert par rapport à un poêle à granulés moderne ?",
        "expected_sources": ["bois_energie_wiki.txt"],
        "out_of_corpus": False,
    },
    {
        "id": "BONUS",
        "question": "Quel est le prix moyen du kilowatt-heure en Australie en 2026 ?",
        "expected_sources": [],
        "out_of_corpus": True,
    },
]


def run_eval(k: int = 4) -> None:
    results = []
    source_hits = 0
    citation_hits = 0
    total_time = 0.0

    print(f"Évaluation de {len(BENCHMARK)} questions sur {API_URL} (k={k})...\n")

    for item in BENCHMARK:
        t0 = time.perf_counter()
        resp = httpx.post(
            API_URL,
            json={"question": item["question"], "k": k},
            timeout=120.0,
        )
        resp.raise_for_status()
        elapsed = time.perf_counter() - t0
        total_time += elapsed

        data = resp.json()
        answer = data["reponse"]
        returned_sources = [s["source"] for s in data.get("sources", [])]
        top_score = data["sources"][0]["score"] if data.get("sources") else 0.0

        if item["out_of_corpus"]:
            ok = "je ne sais pas" in answer.lower()
            has_citation = True
            status = "OK (refus)" if ok else "ÉCHEC (hallucination)"
        else:
            ok = any(src in returned_sources for src in item["expected_sources"])
            has_citation = bool(re.search(r"\[\d+\]", answer))
            status = "OK" if (ok and has_citation) else ("SOURCE MANQUÉE" if not ok else "SANS CITATION")

        if ok:
            source_hits += 1
        if has_citation:
            citation_hits += 1

        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "status": status,
                "latency_s": round(elapsed, 2),
                "top_score": top_score,
                "expected_sources": item["expected_sources"],
                "returned_sources": returned_sources,
                "reponse": answer,
            }
        )

        print(f"[{item['id']:5}] {status:16} | {elapsed:5.1f}s | score={top_score:.2f} | sources={returned_sources}")
        print(f"        Réponse : {answer}\n")

    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    n = len(BENCHMARK)
    print("=" * 75)
    print(
        f"Bilan : {source_hits}/{n} réponses validées ({source_hits / n * 100:.0f} %) | "
        f"Citations : {citation_hits}/{n} | Latence moyenne : {total_time / n:.1f}s"
    )
    print(f"Détail complet enregistré dans {OUTPUT_PATH}")


if __name__ == "__main__":
    run_eval(k=4)