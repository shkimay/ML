import os
import librosa
import joblib
import numpy as np
from tqdm import tqdm
import pandas as pd
from ML_train import extract_features_from_waveform
from ML_train import pre_emphasis
from ML_train import normalize_rms
from ML_train import pad_or_trim

def run_test(test_wav_dir, label_file, model_path="model.pkl", output_file="ranun_test_result.txt"):
    model, best_thresh, kmeans = joblib.load(model_path)
    results = []
    y_preds = []
    y_true = []
    test_file_names = []
    labels = pd.read_csv(label_file, sep=" ", header=None)  # 기본 공백 구분
    test_items = labels[[0, 1, 4]].values.tolist()

    for speaker, fname, true_label_text in tqdm(test_items):
        wav_path = os.path.join(test_wav_dir, fname)
        label = "Error"

        try:
            y, sr = librosa.load(wav_path, sr=16000, dtype=np.float32)

            y = pre_emphasis(y)
            y = normalize_rms(y)
            y = pad_or_trim(y)
            feat = extract_features_from_waveform(y, sr).reshape(1, -1).astype(np.float32)
            gender_proxy = kmeans.predict(feat).astype(np.float32).reshape(1, -1)
            feat_aug = np.hstack([feat, gender_proxy]).astype(np.float32)
            prob = model.predict_proba(feat_aug)[0, 1]
            pred = int(prob >= best_thresh)
            label = "Fake" if pred == 1 else "Real"
        except Exception as e:
            print(f"[!] {fname} 처리 중 오류 발생: {e}")
            pred = 0

        test_file_names.append(fname)
        results.append(f"{fname} {label}")

        y_preds.append(pred)
        y_true.append(1 if true_label_text.strip().lower() == "fake" else 0)

    with open(output_file, "w") as f:
        f.write("\n".join(results))

    print(f"저장 완료: {output_file}")


if __name__ == "__main__":
    test_dir = r"C:\Users\SH\PycharmProjects\PSEL\eval"
    label_path = r"C:\Users\SH\PycharmProjects\PSEL\label\eval_label.txt"
    run_test(test_wav_dir=test_dir, label_file=label_path)
