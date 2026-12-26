"""Demo: what noisy ratings do to the recommendations.

Usage: python -m streamlit run app.py      (after: python -m scripts.save_demo)

The app trains nothing. It only reads saved files:
  data/processed/demo_ml-1m.npz            recommendations (seed 0)
  results/experiment_ml-1m_test.jsonl      scores of the final test run (5 seeds)
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "data" / "processed" / "demo_ml-1m.npz"
SCORES = ROOT / "results" / "experiment_ml-1m_test.jsonl"

NAMES = {
    "adaptive_huber_mf": "MF Huber, δ par utilisateur",
    "huber_mf": "MF Huber, δ global",
    "mf": "MF, perte quadratique",
    "item_knn": "Item-Based",
    "popularity-positive": "Popularité (notes ≥ 4)",
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
KINDS = {"uniform": "Uniforme", "items": "Concentré sur certains films"}
RATES = [0.0, 0.05, 0.1, 0.2]


def fr(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def pct(rate: float) -> str:
    return f"{100 * rate:.0f} %"


@st.cache_data
def load_demo() -> dict:
    with np.load(DEMO) as saved:
        demo = {k: saved[k] for k in saved.files}
    demo["row"] = {key: n for n, key in enumerate(demo["keys"].tolist())}
    return demo


@st.cache_data
def load_scores() -> pd.DataFrame:
    runs = pd.read_json(SCORES, lines=True)
    runs = runs[runs["model"].isin(NAMES)]
    clean = runs[runs["rate"] == 0]
    parts = [pd.concat([clean, runs[(runs["kind"] == k) & (runs["rate"] > 0)]]).assign(kind=k) for k in KINDS]
    df = pd.concat(parts).groupby(["kind", "model", "rate"], as_index=False)["ndcg@10"].mean()
    df = df.rename(columns={"ndcg@10": "ndcg"})
    start = df[df["rate"] == 0].set_index(["kind", "model"])["ndcg"]
    df["loss"] = 100 * (1 - df["ndcg"] / start.loc[list(zip(df["kind"], df["model"]))].to_numpy())
    df["name"] = df["model"].map(NAMES)
    df["noise"] = (100 * df["rate"]).round().astype(int)
    return df


def show_list(demo, movies, liked, others, mark) -> None:
    table = pd.DataFrame({
        "Rang": range(1, len(movies) + 1),
        "Film": demo["titles"][movies],
        "Aimé": ["✓" if i in liked else "" for i in movies],
        mark: ["●" if i not in others else "" for i in movies],
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Rang": st.column_config.NumberColumn(width=45), "Film": st.column_config.TextColumn(width=225),
        "Aimé": st.column_config.TextColumn(width=50), mark: st.column_config.TextColumn(width=70)})


st.set_page_config(page_title="Recommandation robuste au bruit", layout="wide")
st.title("Recommandation robuste au bruit")
if not DEMO.exists() or not SCORES.exists():
    st.error("Fichiers manquants. Lancez d’abord : python -m scripts.save_demo")
    st.stop()
demo, scores = load_demo(), load_scores()

with st.sidebar:
    st.header("Choix")
    rate = st.select_slider("Notes d’entraînement erronées", RATES, value=0.2, format_func=pct)
    kind = st.radio("Type de bruit", list(KINDS), format_func=KINDS.get)
    model = st.selectbox("Modèle", list(NAMES), index=2, format_func=NAMES.get)
    ids = demo["user_ids"].tolist()
    user_id = st.selectbox("Utilisateur", ids, help="Les 992 utilisateurs évalués sur le test")
    st.caption("MovieLens 1M. Rien n’est entraîné ici : l’application lit des résultats déjà enregistrés.")

tab_lists, tab_curves = st.tabs(["Recommandations", "Courbes de dégradation"])

with tab_lists:
    n = ids.index(user_id)
    u = demo["users"][n]
    all_clean = demo["tops"][demo["row"][f"{model}|uniform|0.0"]]
    all_noisy = all_clean if rate == 0 else demo["tops"][demo["row"][f"{model}|{kind}|{rate}"]]
    clean, noisy = all_clean[n].tolist(), all_noisy[n].tolist()
    mean_kept = (all_clean[:, :, None] == all_noisy[:, None, :]).any(axis=2).sum(axis=1).mean()
    liked = set(demo["liked"][demo["liked"][:, 0] == u, 1].tolist())
    kept = len(set(clean) & set(noisy))

    st.subheader(f"{NAMES[model]}, utilisateur {user_id}")
    a, b, c = st.columns(3)
    a.metric("Films gardés malgré le bruit", f"{kept} sur 10")
    b.metric("Films aimés trouvés sans bruit", f"{len(liked & set(clean))} sur 10")
    c.metric(f"Films aimés trouvés avec {pct(rate)} de bruit", f"{len(liked & set(noisy))} sur 10")

    st.markdown(f"En moyenne sur les {len(ids)} utilisateurs, ce modèle garde **{fr(mean_kept, 1)} films sur 10**.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Sans bruit**")
        show_list(demo, clean, liked, set(noisy), "Perdu")
    with right:
        st.markdown(f"**Avec {pct(rate)} de bruit**")
        show_list(demo, noisy, liked, set(clean), "Nouveau")
    st.caption("✓ Aimé : l’utilisateur a donné au moins 4 à ce film dans la période de test. "
               "Un film sans ✓ n’est pas forcément mauvais : il n’a peut-être pas été noté. "
               "Une seule graine est montrée ; un seul utilisateur ne permet pas de comparer les modèles.")

    with st.expander("Films les mieux notés par cet utilisateur à l’entraînement (vraies notes)"):
        own = demo["train"][demo["train"][:, 0] == u]
        own = own[np.argsort(-own[:, 2], kind="stable")][:10]
        st.dataframe(pd.DataFrame({"Film": demo["titles"][own[:, 1]], "Genres": demo["genres"][own[:, 1]],
                                   "Note": own[:, 2]}), hide_index=True, width="stretch")

with tab_curves:
    measure = st.radio("Mesure", ["NDCG@10", "Perte relative"], horizontal=True)
    field, title, fmt = (("ndcg", "NDCG@10 (plus haut = mieux)", ".3f") if measure == "NDCG@10"
                         else ("loss", "Perte de NDCG@10, en % (plus bas = mieux)", ".1f"))
    data = scores[scores["kind"] == kind]
    now = data[(data["model"] == model)].set_index("rate").loc[rate]
    st.subheader(f"Bruit {KINDS[kind].lower()}")
    st.markdown(f"**{NAMES[model]}** : NDCG@10 de {fr(now['ndcg'])} avec {pct(rate)} de bruit, "
                f"soit une perte de {fr(now['loss'], 1)} %.")
    base = alt.Chart(data).encode(
        x=alt.X("noise:Q", title="Notes d’entraînement erronées, en %",
                axis=alt.Axis(values=[0, 5, 10, 20], grid=False)),
        y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=field == "loss")),
        color=alt.Color("name:N", title=None, sort=list(NAMES.values()),
                        scale=alt.Scale(domain=list(NAMES.values()), range=COLORS),
                        legend=alt.Legend(orient="bottom", columns=3, labelLimit=260)),
        tooltip=[alt.Tooltip("name:N", title="Modèle"), alt.Tooltip("noise:Q", title="Bruit, en %"),
                 alt.Tooltip("ndcg:Q", title="NDCG@10", format=".3f"),
                 alt.Tooltip("loss:Q", title="Perte, en %", format=".1f")])
    lines = base.mark_line().encode(strokeWidth=alt.condition(alt.datum.model == model, alt.value(4), alt.value(2)))
    points = base.mark_circle(size=70, opacity=1)
    rule = alt.Chart(pd.DataFrame({"noise": [100 * rate]})).mark_rule(color="#666666", strokeDash=[4, 4]).encode(x="noise:Q")
    st.altair_chart((rule + lines + points).properties(height=420), width="stretch")
    st.caption("Test de MovieLens 1M, 992 utilisateurs, moyenne de 5 graines. "
               "Ligne épaisse : modèle choisi. Ligne pointillée : niveau de bruit choisi.")
    table = data.pivot(index="name", columns="noise", values=field).loc[list(NAMES.values())]
    table.columns = [f"{c} %" for c in table.columns]
    st.dataframe(table.rename_axis("Modèle").map(lambda v: fr(v, 3 if field == "ndcg" else 1)), width="stretch")
