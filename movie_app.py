import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# LOAD DATA
# ---------------------------
@st.cache_data
def load_data():
    # Load Movies
    movies = pd.read_csv(
        "ml-100k/u.item",
        sep='|', encoding='latin-1',
        names=['movie_id','title','release_date','video_release_date','imdb_url',
               'unknown','Action','Adventure','Animation','Children','Comedy','Crime',
               'Documentary','Drama','Fantasy','Film-Noir','Horror','Musical','Mystery',
               'Romance','Sci-Fi','Thriller','War','Western']
    )

    # Load Ratings
    ratings = pd.read_csv(
        "ml-100k/u.data",
        sep='\t',
        names=['user_id','movie_id','rating','timestamp']
    )

    # Create "tags" based on genres
    movies['tags'] = movies.iloc[:, 5:].apply(
        lambda x: " ".join(x.index[x == 1]), axis=1
    )

    # Create similarity matrix
    vectorizer = CountVectorizer()
    vectors = vectorizer.fit_transform(movies['tags'])
    similarity = cosine_similarity(vectors)

    return movies, similarity


# -----------------------------------
# RECOMMEND FUNCTION
# -----------------------------------
def recommend(movie_name, movies, similarity):
    if movie_name not in movies['title'].values:
        return []

    idx = movies[movies['title'] == movie_name].index[0]
    distances = list(enumerate(similarity[idx]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)[1:16]

    recommended = [movies.iloc[i[0]].title for i in distances]
    return recommended


# ---------------------------
# STREAMLIT UI
# ---------------------------
st.title("🎬 Movie Recommender System")

movies, similarity = load_data()

# Genre list
genre_cols = ['Action','Adventure','Animation','Children','Comedy','Crime','Documentary',
              'Drama','Fantasy','Film-Noir','Horror','Musical','Mystery','Romance',
              'Sci-Fi','Thriller','War','Western']

st.subheader("📌 Select a Genre to Filter Movies")
selected_genre = st.selectbox("Choose Genre", ["All Genres"] + genre_cols)

# Apply genre filter
if selected_genre != "All Genres":
    genre_movies = movies[movies[selected_genre] == 1]
else:
    genre_movies = movies

st.write(f"Showing **{len(genre_movies)}** movies")

# Dropdown for selecting a movie
selected_movie = st.selectbox(
    "🎥 Select a Movie for Recommendation",
    genre_movies['title'].values
)

if st.button("Get Recommendations"):
    results = recommend(selected_movie, movies, similarity)
    st.subheader("✨ Recommended Movies:")
    for movie in results:
        st.write(f"- {movie}")
