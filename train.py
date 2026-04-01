import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import joblib


def main(csv_path='songs.csv', out_dir='models'):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    # normalize column names
    df.columns = [c.strip() for c in df.columns]
    # ensure required columns exist
    for col in ['Name', 'Artist', 'Album', 'Popularity', 'Lyrics']:
        if col not in df.columns:
            raise RuntimeError(f"Missing required column: {col}")

    df = df.fillna('')
    # Combine text fields for content-based model
    df['text'] = (df['Name'].astype(str) + ' ' + df['Artist'].astype(str) + ' ' +
                  df['Album'].astype(str) + ' ' + df['Lyrics'].astype(str))

    print('Fitting TF-IDF vectorizer...')
    vectorizer = TfidfVectorizer(max_features=20000, stop_words='english')
    X = vectorizer.fit_transform(df['text'])

    print('Training RandomForest on popularity-based ranking...')
    # Create a popularity-based ranking target (high/low/medium)
    df['popularity_label'] = pd.cut(df['Popularity'], bins=3, labels=['low', 'medium', 'high'])
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, df['popularity_label'])
    
    print('Training ExtraTrees on popularity-based ranking...')
    et = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    et.fit(X, df['popularity_label'])

    print('Saving models and data...')
    joblib.dump(vectorizer, os.path.join(out_dir, 'vectorizer.joblib'))
    joblib.dump(rf, os.path.join(out_dir, 'rf.joblib'))
    joblib.dump(et, os.path.join(out_dir, 'et.joblib'))
    # Save dataframe for quick lookup
    joblib.dump(df, os.path.join(out_dir, 'songs_df.joblib'))

    print('Done. Models saved to', out_dir)


if __name__ == '__main__':
    main()
