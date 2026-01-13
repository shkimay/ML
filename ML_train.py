import os
import numpy as np
import pandas as pd
import librosa
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from spyder_kernels.utils.lazymodules import scipy
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.metrics import precision_recall_curve
import warnings
warnings.filterwarnings("ignore")

label_path = r"C:\Users\SH\PycharmProjects\PSEL\label\train_label.txt"
wav_dir = r"C:\Users\SH\PycharmProjects\PSEL\train"

def extract_features_from_waveform(y, sr):
    # MFCC + Δ + ΔΔ
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.vstack([mfcc, delta, delta2])
    mfcc_stat = np.hstack([np.mean(features, axis=1), np.std(features, axis=1)])

    # Cepstrum
    spectrum = np.abs(librosa.stft(y))
    log_spectrum = np.log1p(np.mean(spectrum, axis=1))
    cepstrum = np.abs(scipy.fftpack.dct(log_spectrum, type=2))
    cepstral_feats = [np.mean(cepstrum[:20]), np.std(cepstrum[:20])]

    # Spectral entropy
    S = np.abs(librosa.stft(y))
    spec_ent_mean, spec_ent_std = compute_spectral_entropy(S)
    return np.hstack([mfcc_stat, cepstral_feats, [spec_ent_mean, spec_ent_std]]).astype(np.float32)

def compute_spectral_entropy(S):
    S += 1e-10
    psd = S / np.sum(S, axis=0, keepdims=True)
    entropy = -np.sum(psd * np.log2(psd), axis=0)
    return np.mean(entropy), np.std(entropy)

def pre_emphasis(y, coef=0.97):
    return np.append(y[0], y[1:] - coef * y[:-1])

def normalize_rms(y, target_rms=0.1):
    rms = np.sqrt(np.mean(y ** 2))
    return y * (target_rms / rms) if rms > 0 else y

def pad_or_trim(y, target_len=32000):
    return y[:target_len] if len(y) > target_len else np.pad(y, (0, target_len - len(y)))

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

            if augment:
                y_noise = y + 0.005 * np.random.randn(len(y))
                y_pitch = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
                for y_aug in [y_pitch, y_noise]:
                    feats_aug = extract_features_from_waveform(y_aug, sr)
                    X_feats.append(feats_aug)
                    y_labels.append(label)
        except Exception as e:
            print(f"Error loading {wav_path}: {e}")

    return np.array(X_feats), np.array(y_labels)

def train_model():
    X, y = load_data(label_path, wav_dir, augment=True)

    kmeans = KMeans(n_clusters=2, random_state=24, n_init='auto')
    gender_proxy = kmeans.fit_predict(X)
    X_augmented = np.hstack([X, gender_proxy.reshape(-1, 1)])

    X_train, X_val, y_train, y_val = train_test_split(X_augmented, y, test_size=0.2, stratify=y, random_state=24)

    param_grid_svm = {
        'pca__n_components': [0.99, 0.98, 0.95],
        'svm__C': [1, 10, 20],
        'svm__gamma': [5e-3, 0.01, 0.1],
        'svm__kernel': ['rbf']
    }
    svm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA()),
        ('svm', SVC(probability=True, class_weight='balanced'))
    ])
    grid_svm = GridSearchCV(svm_pipe, param_grid_svm, cv=4, scoring='accuracy', n_jobs=-1)
    grid_svm.fit(X_train, y_train)
    best_svm = grid_svm.best_estimator_
    svm = best_svm.named_steps['svm']
    print("지원 벡터 개수:", len(svm.support_))

    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    param_grid_xgb = {
        'n_estimators': [150],
        'max_depth': [10, 15],
        'learning_rate': [0.001],
        'subsample': [0.7, 0.8],
        'colsample_bytree': [0.5, 0.6],
        'gamma': [0.01]
    }
    xgb = XGBClassifier(eval_metric='auc', scale_pos_weight=scale_pos_weight, use_label_encoder=False, verbosity=0)
    grid_xgb = GridSearchCV(xgb, param_grid_xgb, cv=3, scoring='accuracy', n_jobs=-1)
    grid_xgb.fit(X_train, y_train)
    best_xgb = grid_xgb.best_estimator_
    print("XGB 트리 수:", best_xgb.n_estimators)
    print("XGB 트리 구조:\n", best_xgb.get_booster().trees_to_dataframe().shape)

    print(grid_svm.best_params_)
    print(grid_xgb.best_params_)

    stacking = StackingClassifier(
        estimators=[('svm', best_svm), ('xgb', best_xgb)],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3, n_jobs=-1
    )
    stacking.fit(X_train, y_train)
    y_prob = stacking.predict_proba(X_val)[:, 1]
    print("로지스틱 회귀 계수 갯수:", stacking.final_estimator_.coef_.shape)

    precision, recall, thresholds = precision_recall_curve(y_val, y_prob)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    best_idx = np.argmax(f1)
    best_thresh = thresholds[best_idx]

    print(f"Best threshold: {best_thresh:.4f} | Best F1: {f1[best_idx]:.4f}")

    joblib.dump((stacking, best_thresh, kmeans), "model.pkl")
    print("저장 완료")

if __name__ == "__main__":
    train_model()
