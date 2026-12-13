
import streamlit as st
import pandas as pd
import joblib
import re

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.neighbors import NearestNeighbors
from difflib import get_close_matches


# ==========================================
# Streamlit Configuration
# ==========================================

st.set_page_config(
    page_title="Content-Based Movie Recommendation",
    layout="wide"
)


# ==========================================
# Directory Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


# ==========================================
# Helper Functions
# ==========================================

def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()


def to_norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


# ==========================================
# Load Dataset and Trained Models
# ==========================================

@st.cache_resource(show_spinner=True)
def load_data_and_model():

    # File paths
    movies_path = DATA_DIR / "movies.csv"
    ratings_path = DATA_DIR / "ratings.csv"

    tfidf_title_path = MODEL_DIR / "tfidf_title.pkl"
    tfidf_genre_path = MODEL_DIR / "tfidf_genre.pkl"
    nn_model_path = MODEL_DIR / "nn_model.pkl"
    titles_index_path = MODEL_DIR / "titles_index.csv"

    # Check file availability
    required_files = [
        movies_path,
        ratings_path,
        tfidf_title_path,
        tfidf_genre_path,
        nn_model_path,
        titles_index_path
    ]

    missing_files = [
        str(path.relative_to(BASE_DIR))
        for path in required_files
        if not path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            "File berikut tidak ditemukan:\n"
            + "\n".join(missing_files)
        )

    # Load datasets
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    df = pd.merge(movies, ratings, on="movieId")

    # Remove unused columns
    df = df.drop(
        columns=["timestamp", "userId", "rating"],
        errors="ignore"
    )

    # Keep one row per movie
    df.drop_duplicates(
        subset=["movieId"],
        inplace=True
    )

    # Preprocessing
    df["title"] = df["title"].apply(
        remove_year_from_title
    )

    df["genre"] = df["genres"].apply(
        lambda x: str(x).split("|")
    )

    df = df.drop(
        columns=["genres"],
        errors="ignore"
    )

    df["title_norm"] = df["title"].apply(to_norm)

    # Load trained models
    tfidf_title: TfidfVectorizer = joblib.load(
        tfidf_title_path
    )

    tfidf_genre: TfidfVectorizer = joblib.load(
        tfidf_genre_path
    )

    nn: NearestNeighbors = joblib.load(
        nn_model_path
    )

    # Load training index
    idx_map = pd.read_csv(titles_index_path)

    idx_map = (
        idx_map
        .drop_duplicates(subset=["movieId"])
        .sort_values("training_index")
    )

    # Reorder dataframe to match training order
    df = idx_map[["movieId"]].merge(
        df,
        on="movieId",
        how="left",
        sort=False
    )

    # Check missing movies
    if df["title"].isna().any():
        raise ValueError(
            "Terdapat movieId pada titles_index.csv "
            "yang tidak ditemukan dalam dataset movies.csv."
        )

    # Transform features
    X_title = tfidf_title.transform(df["title"])

    X_genre = tfidf_genre.transform(
        df["genre"].apply(
            lambda xs: " ".join(xs)
        )
    )

    X = hstack([
        X_title,
        X_genre
    ])

    # Validate model and dataset dimensions
    n_fit = nn._fit_X.shape[0]

    if n_fit != X.shape[0]:
        raise ValueError(
            f"Model/data mismatch: model rows={n_fit}, "
            f"current rows={X.shape[0]}. "
            "Pastikan titles_index.csv dan dataset "
            "berasal dari proses training yang sama."
        )

    # Mapping normalized title to index
    norm_to_index = {
        title: i
        for i, title in enumerate(
            df["title_norm"].values
        )
    }

    return df, X, nn, norm_to_index


# Load application data
df, X, nn, norm_to_index = load_data_and_model()


# ==========================================
# Movie Recommendation Function
# ==========================================

def recommend_movies(
    movie_title: str,
    num_recommendations: int = 5
):

    query_norm = to_norm(movie_title)

    if query_norm not in norm_to_index:

        # Find similar movie titles
        candidates = list(norm_to_index.keys())

        suggestions = get_close_matches(
            query_norm,
            candidates,
            n=5,
            cutoff=0.6
        )

        return [], (
            "Film tidak ditemukan. Mungkin maksud Anda: "
            + ", ".join([
                df["title"].iloc[norm_to_index[s]]
                for s in suggestions
            ])
            if suggestions
            else "Film tidak ditemukan dalam dataset."
        )

    # Get movie index
    idx = norm_to_index[query_norm]

    k = min(
        num_recommendations + 50,
        X.shape[0]
    )

    # Find nearest neighbors
    distances, indices = nn.kneighbors(
        X[idx],
        n_neighbors=k
    )

    recs = []
    seen_idx = {idx}
    seen_titles = {df["title"].iloc[idx]}

    for dist, i in zip(
        distances[0],
        indices[0]
    ):

        title_i = df["title"].iloc[i]

        # Skip the input movie and duplicate titles
        if i in seen_idx or title_i in seen_titles:
            continue

        similarity = 1.0 - float(dist)

        recs.append((
            title_i,
            similarity
        ))

        seen_idx.add(i)
        seen_titles.add(title_i)

        if len(recs) >= num_recommendations:
            break

    if not recs:
        return [], "Tidak ada rekomendasi yang ditemukan."

    return recs, ""


# ==========================================
# Streamlit User Interface
# ==========================================

st.title("Content-Based Movie Recommendation")

st.subheader(
    f"Daftar Film Tersedia ({df['title'].nunique()})"
)

with st.expander("Lihat semua judul"):

    st.caption(
        "Daftar ini hanya untuk referensi - "
        "ketik judul di kotak pencarian di bawah."
    )

    st.dataframe(
        pd.DataFrame({
            "Title": sorted(df["title"].unique())
        }),
        use_container_width=True,
        hide_index=True
    )


# Movie input
movie_input = st.text_input(
    "Judul film:"
)


# Number of recommendations
num_recommendations = st.number_input(
    "Jumlah rekomendasi:",
    min_value=1,
    max_value=20,
    value=5,
    step=1
)


# Display recommendations
if movie_input:

    recs, msg = recommend_movies(
        movie_input,
        int(num_recommendations)
    )

    if msg and "Film tidak ditemukan" in msg:

        st.warning(msg)

    elif recs:

        st.subheader(
            f"Rekomendasi untuk "
            f"'{remove_year_from_title(movie_input)}':"
        )

        for i, (title, sim) in enumerate(
            recs,
            start=1
        ):

            st.write(
                f"{i}. {title} - Similarity: {sim:.3f}"
            )

    if msg and "Tidak ada rekomendasi" in msg:

        st.info(msg)
