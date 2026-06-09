import msvcrt
import os
import shutil
import subprocess
import time
import wave
from amd.ai_analyze import classify
from loguru import logger
import joblib


BASE_DIR = os.path.join(os.getcwd(), "AI_SRC", "FILES")
CHECKED = os.path.join(BASE_DIR, "CHECKED")
RESULTS = os.path.join(BASE_DIR, "RESULTS")

UNCHECKED = os.path.join(BASE_DIR, "UNCHECKED")

HUMAN = os.path.join(CHECKED, "HUMAN")
MACHINE = os.path.join(CHECKED, "MACHINE")
SILENCE = os.path.join(CHECKED, "SILENCE")
UNKNOWN = os.path.join(CHECKED, "UNKNOWN")
SHORT4 = os.path.join(BASE_DIR, "SHORT4")


HUMAN_RESULT = os.path.join(RESULTS, "HUMAN")
MACHINE_RESULT = os.path.join(RESULTS, "MACHINE")
SILENCE_RESULT = os.path.join(RESULTS, "SILENCE")
UNKNOWN_RESULT = os.path.join(RESULTS, "UNKNOWN")


for d in [UNCHECKED, HUMAN, MACHINE, SILENCE, UNKNOWN, HUMAN_RESULT, MACHINE_RESULT,SILENCE_RESULT,UNKNOWN_RESULT]:
    os.makedirs(d, exist_ok=True)


model = joblib.load(os.path.join(os.getcwd(), "amd/model.pkl"))


def play_until_key(path, file, duration):
    logger.info(f"▶ {file}")
    ffplay_path = os.path.join(os.getcwd(), "amd/ffplay.exe")
    proc = subprocess.Popen([
        ffplay_path,
        "-nodisp",
        "-autoexit",
        "-loglevel", "quiet",
        "-loop", "0",   # 🔥 бесконечный повтор
        path
    ])

    start_time = time.time()

    while True:
        current = (time.time() - start_time) % duration

        print(f"\r⏱ {current:.2f} / {duration:.2f}", end="")

        # клавиши
        if msvcrt.kbhit():
            key = msvcrt.getch()

            if key in (b'\x00', b'\xe0'):
                continue

            key = key.decode().lower()

            if key in ["1", "2", "3", "4", "5", "s", "q"]:
                proc.kill()
                proc.wait()

                print()  # перенос строки
                return key

        time.sleep(0.05)

def get_duration(path):
    with wave.open(path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate)


def main(check: str = None, _len: int = 100, min_duration: int = 0):
    if check == "h":
        files = sorted([f for f in os.listdir(HUMAN_RESULT) if f.endswith(".wav")])
    elif check == "m":
        files = sorted([f for f in os.listdir(MACHINE_RESULT) if f.endswith(".wav")])
    elif check == "s":
        files = sorted([f for f in os.listdir(SILENCE_RESULT) if f.endswith(".wav")])
    elif check == "u":
        files = sorted([f for f in os.listdir(UNKNOWN_RESULT) if f.endswith(".wav")])
    else:
        files = sorted([f for f in os.listdir(UNCHECKED) if f.endswith(".wav")])

    logger.info(f"Найдено файлов: {len(files)}")
    counter = 0
    check_flag = None
    for file in files[:_len]:

        if check == "h":
            path = os.path.join(HUMAN_RESULT, file)
            check_flag = 1
        elif check == "m":
            path = os.path.join(MACHINE_RESULT, file)
            check_flag = 2
        elif check == "s":
            path = os.path.join(SILENCE_RESULT, file)
            check_flag = 3
        elif check == "u":
            path = os.path.join(UNKNOWN_RESULT, file)
            check_flag = 4
        else:
            path = os.path.join(UNCHECKED, file)

        duration = get_duration(path)
        if min_duration != 0:

            if duration <= min_duration:
                shutil.move(path, os.path.join(SHORT4, file))
                logger.debug(f"Запись короче {min_duration} секунд, перемещаем в SHORT4: {file}")
                continue
        # logger.debug(f"Длительность: {duration}")
        logger.info("Клавиши: 1-HUMAN, 2-MACHINE, 3-SILENCE, 4-UNKNOWN, s-SKIP, q-ВЫХОД")

        if check is None:
            label, conf = classify(path)

            if label == "HUMAN":
                dst = os.path.join(HUMAN_RESULT, file)
            elif label == "MACHINE":
                dst = os.path.join(MACHINE_RESULT, file)
            elif label == "SILENCE":
                dst = os.path.join(SILENCE_RESULT, file)
            elif label == "UNKNOWN":
                dst = os.path.join(UNKNOWN_RESULT, file)
            else:
                dst = os.path.join(UNKNOWN_RESULT, file)

            shutil.move(path, dst)

            logger.info(f"{file} -> {label} -> {conf}")

        else:
            logger.debug(f"{path=}")
            key = play_until_key(path, file, duration)

            if key == "1":
                if check_flag == 1:
                    counter += 1
                shutil.move(path, os.path.join(HUMAN, file))
                logger.info("→ HUMAN")

            elif key == "2":
                if check_flag == 2:
                    counter += 1
                shutil.move(path, os.path.join(MACHINE, file))
                logger.info("→ MACHINE")

            elif key == "3":
                if check_flag == 3:
                    counter += 1
                shutil.move(path, os.path.join(SILENCE, file))
                logger.info("→ SILENCE")

            elif key == "4":
                if check_flag == 4:
                    counter += 1
                shutil.move(path, os.path.join(UNKNOWN, file))
                logger.info("→ UNKNOWN")

            elif key == "s":
                logger.info("→ Пропустить")

            logger.info(f"✓ Готово {file} [{counter} / {len(files[:_len])}]")


if __name__ == "__main__":
    main(check="u", _len=3000, min_duration=2)

