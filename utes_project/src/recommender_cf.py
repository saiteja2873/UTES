from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split

def compute_accuracy(y_true, y_pred, threshold=3.5):
    y_true_bin = (y_true >= threshold).astype(int)
    y_pred_bin = (y_pred >= threshold).astype(int)
    return accuracy_score(y_true_bin, y_pred_bin)

def precision_recall_at_k(pred_matrix, true_matrix, k=5, threshold=3.5):
    precisions, recalls = [], []
    for user in true_matrix.index:
        if user not in pred_matrix.index:
            continue
        pred_ratings = pred_matrix.loc[user]
        true_ratings = true_matrix.loc[user]

        top_k = pred_ratings.nlargest(k).index
        relevant = true_ratings[true_ratings >= threshold].index

        if len(relevant) == 0:
            continue

        hits = len(set(top_k) & set(relevant))
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))

    return np.mean(precisions), np.mean(recalls)

def train_cf_model(interactions_csv='data/synthetic/interactions.csv'):
    df = pd.read_csv(interactions_csv)

    user_item_matrix = df.pivot_table(index='user_id', columns='place_id', values='rating').fillna(0)

    train_users, test_users = train_test_split(user_item_matrix.index, test_size=0.2, random_state=42)
    train_matrix = user_item_matrix.loc[train_users]
    test_matrix = user_item_matrix.loc[test_users]

    svd = TruncatedSVD(n_components=50, random_state=42)
    user_factors = svd.fit_transform(train_matrix)
    item_factors = svd.components_.T
    reconstructed = np.dot(user_factors, item_factors.T)

    preds_df = pd.DataFrame(reconstructed, index=train_matrix.index, columns=train_matrix.columns)

    y_true, y_pred = [], []
    for user in test_matrix.index:
        for place in test_matrix.columns:
            true_rating = test_matrix.loc[user, place]
            if true_rating > 0:
                y_true.append(true_rating)
                y_pred.append(preds_df.loc[user, place] if user in preds_df.index else 0)

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    accuracy = compute_accuracy(y_true, y_pred)
    precision, recall = precision_recall_at_k(preds_df, test_matrix)

    return svd, {
        'rmse': rmse,
        'mae': mae,
        'accuracy': accuracy,
        'precision@5': precision,
        'recall@5': recall
    }

if __name__ == '__main__':
    model, stats = train_cf_model()
    print('CF Model stats:', stats)
