import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

API_URL = "http://127.0.0.1:8000"
CLEAN_DIR = Path("data/clean")
CHUNKS_PATH = Path("data/chunks.json")
VECTORS_PATH = Path("data/vectors.npy")
MIN_SCORE = 0.60

st.set_page_config(
    page_title="NeuroLex RAG — Énergies renouvelables",
    page_icon="⚡",
    layout="wide",
)


def classify_theme(source: str) -> str:
    """Regroupe les 20 sources par grand thème pour faciliter la lecture de la carte 2D."""
    s = source.lower()
    if "eolien" in s:
        return "Éolien"
    if "solaire" in s:
        return "Solaire"
    if any(k in s for k in ("geothermie", "hydro", "biogaz", "bois")):
        return "Hydro / Géothermie / Bioénergies"
    if any(k in s for k in ("loi_", "cour_comptes", "vie_publique", "ecologie", "plan_batiment", "culture")):
        return "Cadre légal, planification & soutiens"
    return "Chiffres clés & synthèses ENR"


@st.cache_data(show_spinner=False)
def load_corpus_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Charge les documents nettoyés, les passages et la matrice de vecteurs."""
    clean_files = sorted(CLEAN_DIR.glob("*.json"))
    docs_rows = []
    for p in clean_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        docs_rows.append(
            {
                "source": d["source"],
                "format": d["format"].upper(),
                "nb_caracteres": d["nb_caracteres"],
                "nb_pages": d.get("nb_pages", 0),
                "theme": classify_theme(d["source"]),
            }
        )
    df_docs = pd.DataFrame(docs_rows)

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    df_chunks = pd.DataFrame(chunks)
    df_chunks["longueur"] = df_chunks["texte"].str.len()
    df_chunks["format"] = df_chunks["format"].str.upper()
    df_chunks["theme"] = df_chunks["source"].apply(classify_theme)

    if not df_docs.empty and not df_chunks.empty:
        counts = df_chunks.groupby("source").size().rename("nb_passages")
        df_docs = df_docs.merge(counts, on="source", how="left").fillna({"nb_passages": 0})
        df_docs["nb_passages"] = df_docs["nb_passages"].astype(int)

    vectors = np.load(VECTORS_PATH)
    return df_docs, df_chunks, vectors


@st.cache_data(show_spinner="Calcul de la projection 2D des embeddings...")
def compute_projection(
    vectors: np.ndarray,
    method: str,
    forced_ids: tuple[str, ...],
    chunk_ids: tuple[str, ...],
) -> tuple[np.ndarray, list[int]]:
    """
    Projette les embeddings 384D en 2D via PCA (complet) ou t-SNE (échantillon 1500).
    Force l'inclusion des passages retrouvés (forced_ids) pour garantir l'affichage de toutes les étoiles.
    """
    n = len(vectors)
    if method == "PCA (tous les passages — rapide)":
        coords = PCA(n_components=2, random_state=42).fit_transform(vectors)
        return coords, list(range(n))

    id_to_idx = {cid: idx for idx, cid in enumerate(chunk_ids)}
    mandatory = [id_to_idx[cid] for cid in forced_ids if cid in id_to_idx]
    mandatory_set = set(mandatory)

    sample_size = min(1500, n)
    remaining_needed = max(0, sample_size - len(mandatory))

    rng = np.random.default_rng(42)
    candidates = [i for i in range(n) if i not in mandatory_set]
    sampled_rest = rng.choice(candidates, size=min(remaining_needed, len(candidates)), replace=False).tolist()

    indices = sorted(set(mandatory + sampled_rest))
    perplexity = min(35, max(5, len(indices) - 1))

    coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(vectors[indices])
    return coords, indices


def fetch_api_stats() -> dict | None:
    """Interroge GET /stats pour vérifier que l'API FastAPI est en ligne."""
    try:
        r = requests.get(f"{API_URL}/stats", timeout=3)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException:
        return None


def render_sources(sources: list[dict]) -> None:
    """Affiche le bloc dépliable complet des sources citées (fichier, page PDF, proximité, texte intégral)."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            page = src.get("page", 0)
            ref = f"**[{idx}] {src['source']}**"
            if page and page > 0:
                ref += f" — page {page}"
            st.markdown(f"{ref} · proximité `{src['score']:.4f}` · id `{src.get('id', '')}`")

            st.markdown(
                f"<div style='padding:10px 12px; border-left:3px solid #2563eb; "
                f"background-color:rgba(37,99,235,0.06); border-radius:4px; "
                f"white-space:pre-wrap; font-size:0.92rem;'>{src['texte']}</div>",
                unsafe_allow_html=True,
            )
            if idx < len(sources):
                st.write("")


# --- État de session ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
if "last_question" not in st.session_state:
    st.session_state.last_question = ""

# --- Barre latérale ---
with st.sidebar:
    st.title("⚡ NeuroLex RAG")
    st.caption("Énergies renouvelables en France (100 % local)")

    view = st.radio(
        "Navigation",
        ["💬 Assistant RAG", "📊 Analyse & Dataviz"],
        label_visibility="collapsed",
    )

    st.divider()
    stats = fetch_api_stats()
    if stats:
        st.success(f"API en ligne · {stats['total_chunks']} passages indexés")
        st.caption(f"Embedding : `{stats['embedding_model']}`")
    else:
        st.error("API hors ligne. Lancez `uvicorn api:app --reload` dans un terminal.")

    if view == "💬 Assistant RAG":
        st.divider()
        k = st.slider(
            "Nombre de passages (K)",
            min_value=1,
            max_value=10,
            value=4,
            help="Nombre de passages les plus proches injectés dans le prompt du LLM.",
        )

        if st.button("Effacer la conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_sources = []
            st.session_state.last_question = ""
            st.rerun()

# ==============================================================================
# VUE 1 : ASSISTANT CONVERSATIONNEL RAG
# ==============================================================================
if view == "💬 Assistant RAG":
    st.header("Assistant documentaire — Énergies renouvelables en France")
    st.caption("Posez une question en langage naturel : les réponses s'appuient uniquement sur les 20 documents du corpus.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    if prompt := st.chat_input("Votre question (ex. Quelles régions concentrent le parc éolien français ?)..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Recherche sémantique et rédaction locale en cours..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/chat",
                        json={"question": prompt, "k": k},
                        timeout=120,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    answer = data["reponse"]
                    sources = data.get("sources", [])

                    st.markdown(answer)
                    render_sources(sources)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                    st.session_state.last_sources = sources
                    st.session_state.last_question = prompt
                except requests.exceptions.ConnectionError:
                    st.error(
                        "Impossible de contacter l'API FastAPI sur `http://127.0.0.1:8000`. "
                        "Vérifiez que `uvicorn api:app --reload` est bien démarré."
                    )
                except requests.exceptions.Timeout:
                    st.error(
                        "Délai dépassé : le LLM local met trop de temps à répondre. "
                        "Essayez de réduire K dans la barre latérale."
                    )
                except requests.exceptions.HTTPError as exc:
                    detail = ""
                    try:
                        detail = exc.response.json().get("detail", "")
                    except Exception:
                        detail = exc.response.text
                    st.error(f"Erreur renvoyée par l'API ({exc.response.status_code}) : {detail}")

# ==============================================================================
# VUE 2 : ANALYSE EXPLORATOIRE & ESPACE VECTORIEL
# ==============================================================================
else:
    st.header("Analyse du corpus et de l'espace vectoriel")
    st.caption("Exploration interactive des 20 documents nettoyés, des 7 051 passages et des embeddings 384D.")

    if not CHUNKS_PATH.exists() or not VECTORS_PATH.exists():
        st.warning("Fichiers `data/chunks.json` ou `data/vectors.npy` introuvables. Exécutez `chunk_embed.py`.")
        st.stop()

    df_docs, df_chunks, vectors = load_corpus_data()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents sources", len(df_docs), "4 formats")
    c2.metric("Passages indexés", f"{len(df_chunks):,}".replace(",", " "))
    c3.metric("Volume texte nettoyé", f"{df_docs['nb_caracteres'].sum() / 1e6:.2f} M car.")
    c4.metric("Longueur moyenne", f"{df_chunks['longueur'].mean():.0f} car.", "plafond 500")

    st.divider()

    # --- Graphique 1 & Graphique 2 côte à côte ---
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("1. Volume du corpus par document et format")
        metric_choice = st.radio(
            "Métrique affichée",
            ["Nombre de passages", "Nombre de caractères"],
            horizontal=True,
        )
        y_col = "nb_passages" if metric_choice == "Nombre de passages" else "nb_caracteres"
        df_sorted = df_docs.sort_values(y_col, ascending=True)

        fig_docs = px.bar(
            df_sorted,
            x=y_col,
            y="source",
            color="format",
            orientation="h",
            hover_data=["theme", "nb_passages", "nb_caracteres"],
            labels={
                "source": "",
                "nb_passages": "Passages",
                "nb_caracteres": "Caractères",
                "format": "Format",
            },
            height=500,
        )
        fig_docs.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend_title_text="Format")
        st.plotly_chart(fig_docs, use_container_width=True)

    with col_right:
        st.subheader("2. Distribution de la taille des passages")
        selected_formats = st.multiselect(
            "Filtrer par format",
            options=sorted(df_chunks["format"].unique()),
            default=sorted(df_chunks["format"].unique()),
        )
        df_filtered = df_chunks[df_chunks["format"].isin(selected_formats)]

        fig_hist = px.histogram(
            df_filtered,
            x="longueur",
            color="format",
            nbins=30,
            barmode="overlay",
            opacity=0.75,
            labels={"longueur": "Longueur du passage (caractères)", "count": "Nombre de passages"},
            height=456,
        )
        if not df_filtered.empty:
            mean_len = df_filtered["longueur"].mean()
            fig_hist.add_vline(
                x=mean_len,
                line_dash="dash",
                line_color="black",
                annotation_text=f"Moyenne : {mean_len:.0f} car.",
                annotation_position="top left",
            )
        fig_hist.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend_title_text="Format")
        st.plotly_chart(fig_hist, use_container_width=True)

    st.divider()

    # --- Graphique 3 : Carte sémantique 2D ---
    st.subheader("3. Carte sémantique 2D de l'espace vectoriel (384D → 2D)")
    p1, p2 = st.columns([2, 1])
    with p1:
        proj_method = st.radio(
            "Algorithme de projection",
            ["PCA (tous les passages — rapide)", "t-SNE (échantillon 1 500 — clusters fins)"],
            horizontal=True,
        )
    with p2:
        color_by = st.selectbox("Colorer par", ["Thématique ENR", "Format", "Document source"])

    forced_ids = tuple(s["id"] for s in st.session_state.last_sources if "id" in s)
    chunk_ids = tuple(df_chunks["id"].tolist())

    coords, indices = compute_projection(vectors, proj_method, forced_ids, chunk_ids)
    df_proj = df_chunks.iloc[indices].copy().reset_index(drop=True)
    df_proj["x"] = coords[:, 0]
    df_proj["y"] = coords[:, 1]
    df_proj["extrait"] = df_proj["texte"].str.slice(0, 140) + "..."

    color_col = {"Thématique ENR": "theme", "Format": "format", "Document source": "source"}[color_by]

    fig_map = px.scatter(
        df_proj,
        x="x",
        y="y",
        color=color_col,
        hover_data={"source": True, "format": True, "page": True, "extrait": True, "x": False, "y": False},
        opacity=0.65,
        height=580,
    )
    fig_map.update_traces(marker=dict(size=5))

    if st.session_state.last_sources:
        coord_by_id = {row["id"]: (row["x"], row["y"], row["source"]) for _, row in df_proj.iterrows()}
        hit_x, hit_y, hit_labels, hit_hover = [], [], [], []
        for rank, src in enumerate(st.session_state.last_sources, start=1):
            sid = src.get("id")
            if sid in coord_by_id:
                hx, hy, hsrc = coord_by_id[sid]
                hit_x.append(hx)
                hit_y.append(hy)
                hit_labels.append(f"#{rank}")
                hit_hover.append(f"#{rank} ({src['score']:.2f}) — {hsrc}<br>{src['texte'][:140]}...")

        if hit_x:
            fig_map.add_scatter(
                x=hit_x,
                y=hit_y,
                mode="markers+text",
                text=hit_labels,
                textposition="top center",
                name="Passages retrouvés (dernière question)",
                marker=dict(size=15, color="red", symbol="star", line=dict(width=1.5, color="black")),
                hovertext=hit_hover,
            )
            st.info(
                f"**{len(hit_x)}/{len(st.session_state.last_sources)}** passages projetés en étoiles rouges "
                f"pour la dernière question : *« {st.session_state.last_question} »*"
            )

    fig_map.update_layout(
        xaxis_title="Composante 1",
        yaxis_title="Composante 2",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.divider()

    # --- Graphique 4 & Graphique 5 : Couverture thématique et scores de la dernière requête ---
    g4, g5 = st.columns(2)

    with g4:
        st.subheader("4. Couverture thématique par format")
        df_theme_fmt = (
            df_chunks.groupby(["theme", "format"], as_index=False)
            .size()
            .rename(columns={"size": "nb_passages"})
        )
        fig_theme = px.bar(
            df_theme_fmt,
            x="nb_passages",
            y="theme",
            color="format",
            orientation="h",
            barmode="stack",
            labels={"theme": "", "nb_passages": "Nombre de passages", "format": "Format"},
            height=380,
        )
        fig_theme.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend_title_text="Format")
        st.plotly_chart(fig_theme, use_container_width=True)

    with g5:
        st.subheader("5. Scores cosinus de la dernière requête")
        if st.session_state.last_sources:
            df_scores = pd.DataFrame(
                [
                    {
                        "rang": f"#{i} · {s['source']}",
                        "score": float(s["score"]),
                        "page": s.get("page", 0),
                    }
                    for i, s in enumerate(st.session_state.last_sources, start=1)
                ]
            ).iloc[::-1]

            fig_scores = px.bar(
                df_scores,
                x="score",
                y="rang",
                orientation="h",
                range_x=[0, 1.0],
                labels={"score": "Similarité cosinus", "rang": ""},
                height=380,
            )
            fig_scores.add_vline(
                x=MIN_SCORE,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Seuil ({MIN_SCORE:.2f})",
                annotation_position="top right",
            )
            fig_scores.update_layout(margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_scores, use_container_width=True)
        else:
            st.info("Posez une question dans **💬 Assistant RAG** pour afficher les scores des passages retrouvés.")

    if st.session_state.last_sources:
        st.subheader("Détail des passages retrouvés (texte intégral)")
        df_detail = pd.DataFrame(
            [
                {
                    "Rang": f"#{i}",
                    "Score": round(float(s["score"]), 4),
                    "Source": s["source"],
                    "Page": s.get("page", 0) if s.get("page", 0) > 0 else "-",
                    "Texte complet": s["texte"],
                }
                for i, s in enumerate(st.session_state.last_sources, start=1)
            ]
        )
        st.dataframe(df_detail, use_container_width=True, hide_index=True)