import os
from flask import Flask, request, jsonify, send_from_directory
import joblib

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_ROOT, 'models')

app = Flask(__name__, static_folder='static')

# Load models once at startup
vec = None
rf = None
et = None
songs = None

def init_models():
    global vec, rf, et, songs
    print('Loading vectorizer...')
    vec = joblib.load(os.path.join(MODEL_DIR, 'vectorizer.joblib'))
    print('Loading RandomForest...')
    rf = joblib.load(os.path.join(MODEL_DIR, 'rf.joblib'))
    print('Loading ExtraTrees...')
    et = joblib.load(os.path.join(MODEL_DIR, 'et.joblib'))
    print('Loading songs dataframe...')
    songs = joblib.load(os.path.join(MODEL_DIR, 'songs_df.joblib'))
    print('All models loaded successfully!')


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json() or {}
    model = data.get('model', 'randomforest')
    query = data.get('query', '')
    n = int(data.get('n', 10))

    if not query:
        return jsonify({'error': 'query is required'}), 400

    # Try to detect if the user typed a song title from the dataset.
    match = None
    try:
        q_lower = query.strip().lower()
        if 'Name' in songs.columns:
            # exact title match first
            exact = songs[songs['Name'].astype(str).str.strip().str.lower() == q_lower]
            if not exact.empty:
                match = exact.iloc[0]
            else:
                contains = songs[songs['Name'].astype(str).str.lower().str.contains(q_lower)]
                if not contains.empty:
                    match = contains.iloc[0]
    except Exception:
        match = None

    qv = vec.transform([query])
    min_required = 30
    n_req = max(n, min_required)
    total_songs = len(songs)

    results = []
    existing_songs = set()  # Track (Name, Artist) to prevent duplicates

    # Helper function to add unique song
    def add_unique_song(song_dict):
        key = (song_dict['Name'], song_dict['Artist'])
        if key not in existing_songs:
            results.append(song_dict)
            existing_songs.add(key)
            return True
        return False

    # If the query matched an existing song title, return songs with similar popularity
    if match is not None:
        try:
            song_popularity_label = match.get('popularity_label', 'medium')
        except Exception:
            song_popularity_label = 'medium'

        if 'popularity_label' in songs.columns:
            similar_songs = songs[songs['popularity_label'] == song_popularity_label]
        else:
            similar_songs = songs

        similar_songs = similar_songs.sort_values(by='Popularity', ascending=False)
        for _, row in similar_songs.head(max(n, 30)).iterrows():
            add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})

        # If not enough, pad with most popular overall
        if len(results) < max(n, 30):
            popular = songs.sort_values(by='Popularity', ascending=False)
            for _, row in popular.iterrows():
                add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})
                if len(results) >= max(n, 30):
                    break

        return jsonify({'results': results})

    if model == 'randomforest':
        # Use RandomForest predictions
        try:
            pred_label = rf.predict(qv)[0]
            if 'popularity_label' in songs.columns:
                pred_songs = songs[songs['popularity_label'] == pred_label]
            else:
                pred_songs = songs
            pred_songs = pred_songs.sort_values(by='Popularity', ascending=False)
            for _, row in pred_songs.head(n_req).iterrows():
                add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})
                if len(results) >= n_req:
                    break
        except Exception as e:
            print(f'RandomForest error: {e}')
            pass

        # If not enough, pad with popular songs
        if len(results) < n_req:
            popular = songs.sort_values(by='Popularity', ascending=False)
            for _, row in popular.iterrows():
                add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})
                if len(results) >= n_req:
                    break

    elif model == 'extratrees':
        # Use ExtraTrees predictions
        try:
            pred_label = et.predict(qv)[0]
            if 'popularity_label' in songs.columns:
                pred_songs = songs[songs['popularity_label'] == pred_label]
            else:
                pred_songs = songs
            pred_songs = pred_songs.sort_values(by='Popularity', ascending=False)
            for _, row in pred_songs.head(n_req).iterrows():
                add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})
                if len(results) >= n_req:
                    break
        except Exception as e:
            print(f'ExtraTrees error: {e}')
            pass

        # If not enough, pad with popular songs
        if len(results) < n_req:
            popular = songs.sort_values(by='Popularity', ascending=False)
            for _, row in popular.iterrows():
                add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})
                if len(results) >= n_req:
                    break

    elif model == 'ensemble':
        # Vote between RandomForest and ExtraTrees
        votes = []
        try:
            rf_label = rf.predict(qv)[0]
            votes.append(rf_label)
        except Exception:
            pass
        try:
            et_label = et.predict(qv)[0]
            votes.append(et_label)
        except Exception:
            pass

        # Choose most common vote
        voted_label = None
        if votes:
            from collections import Counter
            cnt = Counter(votes)
            voted_label = cnt.most_common(1)[0][0]

        if voted_label is not None:
            if 'popularity_label' in songs.columns:
                pred_songs = songs[songs['popularity_label'] == voted_label]
            else:
                pred_songs = songs
            pred_songs = pred_songs.sort_values(by='Popularity', ascending=False)
            for _, row in pred_songs.head(n_req).iterrows():
                add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})
                if len(results) >= n_req:
                    break

        # If not enough, pad with popular songs
        if len(results) < n_req:
            popular = songs.sort_values(by='Popularity', ascending=False)
            for _, row in popular.iterrows():
                add_unique_song({'Name': row['Name'], 'Artist': row['Artist'], 'Album': row['Album'], 'Popularity': int(row.get('Popularity', 0))})
                if len(results) >= n_req:
                    break

    else:
        return jsonify({'error': 'unknown model'}), 400

    return jsonify({'results': results})


if __name__ == '__main__':
    init_models()
    port = int(os.environ.get('PORT', 5001))
    app.run(debug=True, host='0.0.0.0', port=port)
