import numpy as np
import pandas as pd
import os
import librosa
from tqdm import tqdm
import joblib
from sklearn.metrics import precision_recall_curve, classification_report
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from ML_train import extract_features_from_waveform, pre_emphasis, normalize_rms, pad_or_trim, compute_spectral_entropy

def load_data(label_path, wav_dir, augment=False):
    labels = pd.read_csv(label_path, sep=" ", header=None)
    X_feats, y_labels = [], []

    for idx, row in tqdm(labels.iterrows(), total=len(labels)):
        file_name, label_text = row[1], row[4]
        label = 0 if label_text.lower() == "real" else 1
        wav_path = os.path.join(wav_dir, file_name)
        if not os.path.exists(wav_path): continue

        try:
            y, sr = librosa.load(wav_path, sr=16000)
            y = pre_emphasis(y)
            y = normalize_rms(y)
            y = pad_or_trim(y)
            feats = extract_features_from_waveform(y, sr)
            X_feats.append(feats)
            y_labels.append(label)
        except Exception as e:
            print(f"Error loading {wav_path}: {e}")

    return np.array(X_feats), np.array(y_labels)

def visualize_tsne(X, y, title='t-SNE Projection'):
    tsne = TSNE(n_components=2, perplexity=30, random_state=1, init='pca', learning_rate='auto')
    X_proj = tsne.fit_transform(X)
    plt.figure(figsize=(8, 6))
    plt.scatter(X_proj[y == 0, 0], X_proj[y == 0, 1], label="Real", alpha=0.6, s=10, c='blue')
    plt.scatter(X_proj[y == 1, 0], X_proj[y == 1, 1], label="Fake", alpha=0.6, s=10, c='red')
    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 평가 수행
if __name__ == "__main__":
    label_path = r"C:\Users\SH\PycharmProjects\PSEL\label\test_label.txt"
    wav_dir = r"C:\Users\SH\PycharmProjects\PSEL\test"
    X_test, y_test = load_data(label_path, wav_dir, augment=False)

    model, best_thresh, kmeans = joblib.load("model.pkl")
    gender_proxy_test = kmeans.predict(X_test)
    X_test_aug = np.hstack([X_test, gender_proxy_test.reshape(-1, 1)])

    y_prob = model.predict_proba(X_test_aug)[:, 1]
    y_pred = (y_prob >= best_thresh).astype(int)

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-6)
    best_idx = np.argmax(f1_scores)

    plt.figure(figsize=(8, 5))
    plt.plot(recalls, precisions, label="Precision-Recall Curve")
    plt.scatter(recalls[best_idx], precisions[best_idx], color='red',
                label=f"Best F1 = {f1_scores[best_idx]:.3f}\nThresh = {thresholds[best_idx]:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    visualize_tsne(X_test, y_test, title="t-SNE on Extracted Features")
