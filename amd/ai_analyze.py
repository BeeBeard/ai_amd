import os
import argparse
import joblib
import librosa
import numpy as np
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.join(os.getcwd(), "../AI_SRC", "FILES")
CHECKED = os.path.join(BASE_DIR, "CHECKED")
CLASS_MAP = {
    "HUMAN": 0,
    "MACHINE": 1,
    "SILENCE": 2,
    "UNKNOWN": 3
}

MODEL_PATH = "model.pkl"

MODEL_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_BASE_DIR, "model.pkl")


def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)

    if len(y) == 0:
        return np.zeros(20)

    duration = librosa.get_duration(y=y, sr=sr)
    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))

    # интервалы речи
    intervals = librosa.effects.split(y, top_db=30)
    voiced_len = sum(e - s for s, e in intervals)
    silence_ratio = 1 - (voiced_len / len(y)) if len(y) > 0 else 1.0

    energy = np.sum(y ** 2)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)

    features = [
        duration,
        rms,
        zcr,
        centroid,
        bandwidth,
        rolloff,
        silence_ratio,
        energy,
        len(intervals)
    ]

    features.extend(mfcc_mean)

    return np.array(features)


def load_dataset():
    x, y = [], []

    for class_name, label in CLASS_MAP.items():
        dir_path = os.path.join(CHECKED, class_name)

        if not os.path.exists(dir_path):
            logger.warning(f"Нет папки: {dir_path}")
            continue

        for file in os.listdir(dir_path):
            if file.endswith(".wav"):
                path = os.path.join(dir_path, file)
                try:
                    features = extract_features(path)
                    x.append(features)
                    y.append(label)
                except Exception as e:
                    logger.error(f"Ошибка {class_name} {file}: {e}")

    return np.array(x), np.array(y)


def train():
    logger.info("Загрузка датасета...")
    x, y = load_dataset()

    logger.info(f"Всего файлов: {len(x)}")

    if len(x) == 0:
        logger.error("Нет данных для обучения")
        return

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    logger.info("Обучение...")
    model.fit(x_train, y_train)

    logger.info("Проверка...")
    y_pred = model.predict(x_test)

    logger.info(classification_report(y_test, y_pred))

    logger.info("Сохранение модели...")
    joblib.dump(model, MODEL_PATH)

    logger.success(f"Модель сохранена в {MODEL_PATH}")


def classify(file_path, threshold=0.6):
    if not os.path.exists(MODEL_PATH):
        raise Exception("Модель не найдена, сначала обучи")

    model = joblib.load(MODEL_PATH)

    features = extract_features(file_path)

    # 🔥 быстрый фильтр тишины
    if features[1] < 0.005 and features[7] < 1e-4:
        return "SILENCE", 1.0

    probs = model.predict_proba([features])[0]
    pred = np.argmax(probs)
    confidence = probs[pred]

    label_map = {
        0: "HUMAN",
        1: "MACHINE",
        2: "SILENCE",
        3: "UNKNOWN"
    }

    if confidence < threshold:
        return "UNKNOWN", confidence

    return label_map[pred], confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Обучить модель")
    parser.add_argument("--file", type=str, help="Файл для классификации")

    args = parser.parse_args()

    if args.train:
        train()

    elif args.file:
        label, conf = classify(args.file)
        logger.info(f"Результат: {label} ({conf:.2f})")

    else:
        logger.info("Используй --train или --file path.wav")
