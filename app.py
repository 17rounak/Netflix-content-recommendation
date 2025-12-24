import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Netflix Recommendation System",
    layout="centered"
)

st.title("🎬 Netflix Recommendation System")
st.write(
    """
    A **content-based recommendation system** that suggests Netflix titles
    using **genre-dominant clustering** and **genre overlap ranking**.
    """
)

@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")
    df = df[['title', 'listed_in', 'rating', 'duration', 'release_year']]
    df = df.dropna().reset_index(drop=True)
    return df

df_raw = load_data()

df_feat = df_raw[['listed_in', 'rating', 'duration', 'release_year']].copy()

def clean_duration(x):
    if 'min' in x:
        return int(x.replace(' min', ''))
    else:
        return int(x.split()[0]) * 320

df_feat['duration'] = df_feat['duration'].apply(clean_duration)

df_feat['listed_in'] = df_feat['listed_in'].apply(lambda x: x.split(', '))

genre_dummies = (
    df_feat['listed_in']
    .explode()
    .str.get_dummies()
    .groupby(level=0)
    .sum()
)

df_feat = df_feat.join(genre_dummies)
df_feat = df_feat.drop(columns=['listed_in'])

df_feat['rating'] = df_feat['rating'].astype('category').cat.codes

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_feat.values)

cols = df_feat.columns
rating_idx = cols.get_loc('rating')
duration_idx = cols.get_loc('duration')
year_idx = cols.get_loc('release_year')

X_scaled[:, rating_idx] *= 0.4
X_scaled[:, duration_idx] *= 0.15
X_scaled[:, year_idx] *= 0.05

kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

df_feat['cluster'] = clusters
df_raw['cluster'] = clusters

genre_cols = [
    c for c in df_feat.columns
    if c not in ['rating', 'duration', 'release_year', 'cluster']
]

def recommend_titles(title, n_recommendations=5):
    idx = df_raw.index[df_raw['title'] == title][0]
    cluster_id = df_raw.loc[idx, 'cluster']
    target_genres = df_feat.loc[idx, genre_cols]

    candidates = df_feat[
        (df_feat['cluster'] == cluster_id) & (df_feat.index != idx)
    ].copy()

    candidates['genre_overlap'] = candidates[genre_cols].dot(target_genres)

    top_indices = (
        candidates
        .sort_values('genre_overlap', ascending=False)
        .head(n_recommendations)
        .index
    )

    return df_raw.loc[top_indices, 'title'].tolist()

selected_title = st.selectbox(
    "Choose a Netflix title",
    sorted(df_raw['title'].unique())
)

num_recs = st.slider(
    "Number of recommendations",
    min_value=3,
    max_value=10,
    value=5
)

if st.button("Recommend"):
    st.subheader(f"📌 Recommended for **{selected_title}**")
    recs = recommend_titles(selected_title, num_recs)

    for i, rec in enumerate(recs, 1):
        st.write(f"**{i}. {rec}**")
