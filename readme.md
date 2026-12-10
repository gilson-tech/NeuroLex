# NeuroLex RAG — Assistant documentaire sur les énergies renouvelables en France

## 1. Présentation

**NeuroLex RAG** est un assistant documentaire **100 % local** dédié aux **énergies renouvelables en France** (filières, capacités installées, cadre législatif et soutiens publics).  
Le système s'appuie sur un corpus multi-formats de **20 documents ouverts** (`7 PDF`, `7 HTML`, `3 DOCX`, `3 TXT`) représentant **2 247 103 caractères** nettoyés et **7 051 passages** vectorisés.  
Son objectif est de fournir des réponses factuelles en français avec **citations sourcées** (fichier et page PDF), **double barrière anti-hallucination** et tableau de bord d'analyse exploratoire.

---

## 2. Architecture

### Chaîne complète du pipeline

```text
data/raw/ (20 docs : PDF, HTML, DOCX, TXT)
   │  └─ sources.csv + check_corpus.py (traçabilité, licences et audit)
   ▼
parse.py ──► data/clean/*.json (2 247 103 car. nettoyés, pages PDF conservées)
   ▼
chunk_embed.py ──► data/chunks.json (7 051 passages, max 500 car., overlap 100)
               └─► data/vectors.npy (7051 × 384, MiniLM-L12-v2 local, 10,33 Mo)
   ▼
api.py (FastAPI + ChromaDB persistant + Ollama mistral)
   ├── POST /index   : indexation par lots de 500 dans data/chroma
   ├── GET  /stats   : état de la base vectorielle
   ├── POST /search  : recherche sémantique cosinus (Top-K)
   └── POST /chat    : génération locale contrainte au contexte avec citations
   ▼
app.py (Streamlit + Plotly + scikit-learn)
   ├── Vue 1 : Assistant RAG conversationnel avec sources dépliables
   └── Vue 2 : Analyse exploratoire du corpus et carte 2D PCA / t-SNE
```

## 3. Choix techniques et comparatifs
|Brique|	Choix retenu|	Alternatives écartées|	Justification|
| ------------- | ------------- | ------------- | ------------- |
|Parsing|	pdfplumber, trafilatura, python-docx, re|	PyPDF, BeautifulSoup|	Extraction fidèle page par page (suppression en-têtes répétés ≥ 50 %), isolation automatique du corps HTML et normalisation déterministe.|
|Découpage|	Taille fixe 500 car. (overlap=100) sur fin de phrase|	200, 1000, par paragraphes|	le découpage par paragraphes produisait des blocs jusqu'à 178 548 ce qui causait beaucoup de bruit et un découpage trop petit ne fournissais pas assez de contexte  |
|Embeddings|	paraphrase-multilingual-MiniLM-L12-v2 (384D)|	all-MiniLM-L6-v2, bge-m3|	Modèle multilingue léger (10,33 Mo en float32), rapide sur CPU et adapté au français.|
|Base vectorielle|	ChromaDB (persistant)|	FAISS, Qdrant, pgvector|	Embarquée sans serveur externe, stocke conjointement vecteurs, textes et métadonnées (source, format, page).|
|LLM local|	mistral via Ollama (temperature=0)|	APIs cloud|	Exécution 100 % locale, déterministe, respect strict du prompt système et refus d'hallucination hors corpus.|
|Front-end & Dataviz|	Streamlit, Plotly, scikit-learn|	Gradio, Matplotlib|	Prototypage unifié chat + graphiques interactifs (PCA sur 7 051 vecteurs, t-SNE sur 1 500 passages, surbrillance des sources retrouvées).|

## 4. Installation et lancement

1. Prérequis

### 1. Prérequis
* **Python 3.11+**
* **[Ollama](https://ollama.com/)** installé avec le modèle local `mistral` :

```bash
ollama pull mistral
```
2. Installation des dépendances Python
```bash

python -m venv .venv

.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```
# 1. Extraction, découpage et vectorisation
Téléchargez les 20 documents sources depuis le [dossier Google Drive](https://drive.google.com/drive/folders/1BSLlqEJ8WBZmSyeULJfUzC72h7VpAp_U?usp=sharing) dans `data/raw/`, puis exécutez :
```bash

python organiser_corpus.py

python check_corpus.py

python parse.py

python chunk_embed.py
```
# 2. Démarrer l'API FastAPI (terminal 1)
```bash

uvicorn api:app --reload
```

Puis déclencher l'indexation dans ChromaDB (via http://127.0.0.1:8000/docs ou dans un autre terminal) :
```bash
Invoke-WebRequest -Method Post -Uri "[http://127.0.0.1:8000/index](http://127.0.0.1:8000/index)" -UseBasicParsing
```
# 3. Démarrer l'interface web Streamlit (terminal 2)
```bash

streamlit run app.py
```
# 4. Exécuter les tests automatisés et le benchmark
```bash
pytest -v

python eval.py
```
## 5. Validation qualité et évaluation (pytest & eval.py)

Traçabilité du corpus (sources.csv) : les 20 documents sources, leurs URLs d'origine, leurs licences ouvertes et leurs formats sont consignés dans sources.csv et audités par check_corpus.py.


Benchmark sur questions.md (eval.py, K = 4, modèle mistral) :

10/11 réponses validées automatiquement (91 %) sur la source attendue (et 11/11 factuellement exactes, Q2 étant validée via un document SDES redondant du corpus avec un score de 0,92).

11/11 réponses avec citations explicites ([1]..[4]) et refus d'hallucination validé sur la question hors corpus (score < 0,60).

Latence moyenne : 6,8 s par question en exécution locale.

Tests automatisés (pytest -v) : 9/9 tests passés (nettoyage regex, découpage avec chevauchement, intégrité des 7 051 vecteurs float32 sans NaN, formatage des citations et endpoints FastAPI).

## 6. Limites identifiées et pistes d'amélioration

Déséquilibre du corpus : hal_enr_en_proces_2025.pdf représente ~24 % des passages (> 1 700 chunks) face aux fiches web courtes (< 10 chunks) ;

Prompt système très strict sur les formulations floues ou partielles : si l'utilisateur fait une faute de frappe ou pose une question trop générale (sans formulation exacte présente dans les extraits, par exemple sur un prix moyen non consolidé), le moteur retrouve bien des passages pertinents mais préfère appliquer le refus *« Je ne sais pas »* plutôt que de synthétiser une réponse partielle nuancée
