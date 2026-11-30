import warnings
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

import os
import concurrent.futures
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import bs4 as bs
import pickle
import requests

# ==========================================
# HARDCODED API KEYS (For immediate demo use)
# ==========================================
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "1e9a8541b13e1d9dff9ac2bda6d982e5").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AQ.Ab8RN6JyKoaqDzL2EDw09PVFabnQVAFb6Kx0eF4dl6rojFW3IA").strip()
# ==========================================

# Load Sentiment Analysis Model & Vectorizer (lazy, with fallback training)
SENTIMENT_MODEL = None
SENTIMENT_VECTORIZER = None

def load_sentiment_models():
    global SENTIMENT_MODEL, SENTIMENT_VECTORIZER
    if SENTIMENT_MODEL is not None and SENTIMENT_VECTORIZER is not None:
        return SENTIMENT_MODEL, SENTIMENT_VECTORIZER

    model_path = 'nlp_model.pkl'
    vectorizer_path = 'tranform.pkl'
    try:
        with open(model_path, 'rb') as f:
            SENTIMENT_MODEL = pickle.load(f)
        with open(vectorizer_path, 'rb') as f:
            SENTIMENT_VECTORIZER = pickle.load(f)
    except Exception as exc:
        print(f"Sentiment model load failed ({exc}). Retraining sentiment model...")
        from train_sentiment import train_and_save
        SENTIMENT_MODEL, SENTIMENT_VECTORIZER = train_and_save()
    return SENTIMENT_MODEL, SENTIMENT_VECTORIZER

def analyze_sentiment(review_text):
    clf, vectorizer = load_sentiment_models()
    vector = vectorizer.transform(np.array([review_text]))
    pred = clf.predict(vector)
    return 'Good' if pred[0] == 1 else 'Bad'


DATA = None
COUNT_MATRIX = None

def get_data_and_matrix():
    global DATA, COUNT_MATRIX
    if DATA is None or COUNT_MATRIX is None:
        DATA = pd.read_csv('main_data.csv')
        DATA['movie_title'] = DATA['movie_title'].astype(str).str.lower().str.strip()
        DATA['comb'] = DATA['comb'].fillna('')
        cv = CountVectorizer()
        COUNT_MATRIX = cv.fit_transform(DATA['comb'])
    return DATA, COUNT_MATRIX

def rcmd(m):
    m = str(m).lower().strip()
    data, count_matrix = get_data_and_matrix()
    
    match = data.loc[data['movie_title'] == m]
    if match.empty:
        match = data[data['movie_title'].str.contains(m, case=False, regex=False, na=False)]
    
    if match.empty:
        return None
    
    i = match.index[0]
    similarity_scores = cosine_similarity(count_matrix[i], count_matrix).flatten()
    lst = list(enumerate(similarity_scores))
    lst = sorted(lst, key=lambda x: x[1], reverse=True)
    lst = lst[1:11]
    return [data['movie_title'].iloc[item[0]] for item in lst]

def get_suggestions():
    data, _ = get_data_and_matrix()
    return list(data['movie_title'].astype(str).str.capitalize())

def fetch_single_poster(title):
    try:
        url = "https://api.themoviedb.org/3/search/movie"
        params = {'api_key': TMDB_API_KEY, 'query': title}
        resp = requests.get(url, params=params, timeout=3).json()
        if resp.get('results') and len(resp['results']) > 0 and resp['results'][0].get('poster_path'):
            return f"https://image.tmdb.org/t/p/original{resp['results'][0]['poster_path']}"
    except Exception:
        pass
    return "/static/movie_placeholder.jpeg"

def fetch_person_bio(cast_id):
    try:
        url = f"https://api.themoviedb.org/3/person/{cast_id}"
        p = requests.get(url, params={'api_key': TMDB_API_KEY}, timeout=3).json()
        bdy = p.get('birthday', 'N/A')
        if bdy and bdy != 'N/A':
            bdy = pd.to_datetime(bdy).strftime('%b %d, %Y')
        return {
            'bdy': bdy or 'N/A',
            'bio': p.get('biography', 'N/A') or 'N/A',
            'place': p.get('place_of_birth', 'N/A') or 'N/A'
        }
    except Exception:
        return {'bdy': 'N/A', 'bio': 'N/A', 'place': 'N/A'}

def fetch_tmdb_reviews(movie_id, limit=8):
    reviews = []
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}/reviews"
        resp = requests.get(url, params={'api_key': TMDB_API_KEY}, timeout=5).json()
        for item in resp.get('results', [])[:limit]:
            content = (item.get('content') or '').strip()
            if content:
                author = item.get('author', 'Anonymous')
                reviews.append(f"{content}\n— {author}")
    except Exception as exc:
        print(f"TMDB Reviews Error: {exc}")
    return reviews

def fetch_imdb_reviews(imdb_id, limit=8):
    reviews = []
    if not imdb_id or imdb_id == 'N/A':
        return reviews
    try:
        imdb_headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        }
        imdb_resp = requests.get(
            f'https://www.imdb.com/title/{imdb_id}/reviews',
            headers=imdb_headers,
            timeout=8,
        )
        if imdb_resp.status_code != 200:
            return reviews
