import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path


st.set_page_config(page_title="AI Content Recommendation System", layout="wide")


@st.cache_data
def load_data():
    file_path = Path(__file__).parent / "sample_contents.csv"
    df = pd.read_csv(file_path)
    df = df.fillna("")

    df["combined_text"] = (
        df["genre"].astype(str) + " " +
        df["description"].astype(str) + " " +
        df["keywords"].astype(str)
    )

    return df


def recommend_similar_content(selected_title, df, top_n=5):
    if selected_title not in df["title"].values:
        return pd.DataFrame()

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["combined_text"])

    selected_index = df[df["title"] == selected_title].index[0]
    similarity_scores = cosine_similarity(tfidf_matrix[selected_index:selected_index + 1], tfidf_matrix).flatten()

    similar_indices = similarity_scores.argsort()[::-1]
    similar_indices = [i for i in similar_indices if i != selected_index][:top_n]

    result = df.iloc[similar_indices][["title", "genre", "description", "keywords"]].copy()
    result["similarity_score"] = similarity_scores[similar_indices]
    return result


def build_user_profile(liked_titles, df):
    liked_df = df[df["title"].isin(liked_titles)].copy()
    if liked_df.empty:
        return ""
    return " ".join(liked_df["combined_text"].tolist())


def recommend_from_history(liked_titles, df, top_n=8):
    liked_df = df[df["title"].isin(liked_titles)].copy()
    remaining_df = df[~df["title"].isin(liked_titles)].copy()

    if liked_df.empty or remaining_df.empty:
        return pd.DataFrame()

    corpus = remaining_df["combined_text"].tolist()
    profile = " ".join(liked_df["combined_text"].tolist())

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(corpus + [profile])

    profile_vector = tfidf_matrix[-1]
    item_vectors = tfidf_matrix[:-1]

    similarity_scores = cosine_similarity(profile_vector, item_vectors).flatten()

    remaining_df = remaining_df.copy()
    remaining_df["match_score"] = similarity_scores

    result = remaining_df.sort_values(by="match_score", ascending=False).head(top_n)
    return result[["title", "genre", "description", "keywords", "match_score"]]


def recommend_by_preference(preferred_genre, keyword_input, df, top_n=8):
    filtered_df = df.copy()

    if preferred_genre != "All":
        filtered_df = filtered_df[
            filtered_df["genre"].str.contains(preferred_genre, case=False, na=False)
        ]

    if keyword_input.strip():
        query = keyword_input.strip().lower()
        filtered_df = filtered_df[
            filtered_df["combined_text"].str.lower().str.contains(query, na=False)
        ]

    return filtered_df.head(top_n)[["title", "genre", "description", "keywords"]]


df = load_data()

st.title("AI-Based Content Recommendation System")
st.write("This project recommends content based on similarity, user preferences, and watch history.")

tab1, tab2, tab3 = st.tabs([
    "Recommend by Title",
    "Recommend by Preferences",
    "Recommend by Watch History"
])

with tab1:
    st.subheader("Recommend Similar Content")
    selected_title = st.selectbox("Select a title", df["title"].tolist())

    if st.button("Get Similar Recommendations"):
        recommendations = recommend_similar_content(selected_title, df)
        if recommendations.empty:
            st.warning("No recommendations found.")
        else:
            st.success("Recommended content:")
            st.dataframe(recommendations, use_container_width=True)

with tab2:
    st.subheader("Recommend by User Preferences")

    all_genres = sorted(set(
        genre.strip()
        for genre_list in df["genre"].dropna().tolist()
        for genre in genre_list.split(",")
    ))
    genre_options = ["All"] + all_genres

    preferred_genre = st.selectbox("Select preferred genre", genre_options)
    keyword_input = st.text_input("Enter keyword (optional)", placeholder="e.g. space, action, love, music")

    if st.button("Get Preference-Based Recommendations"):
        pref_recommendations = recommend_by_preference(preferred_genre, keyword_input, df)
        if pref_recommendations.empty:
            st.warning("No content found for selected preferences.")
        else:
            st.success("Recommended content:")
            st.dataframe(pref_recommendations, use_container_width=True)

with tab3:
    st.subheader("Recommend by Watch History")
    liked_titles = st.multiselect("Select titles you like / watched", df["title"].tolist())

    if st.button("Get History-Based Recommendations"):
        history_recommendations = recommend_from_history(liked_titles, df)
        if history_recommendations.empty:
            st.warning("Please select at least one title.")
        else:
            st.success("Recommended content:")
            st.dataframe(history_recommendations, use_container_width=True)

st.markdown("---")
st.caption("Built using Streamlit, Pandas, TF-IDF, and Cosine Similarity.")