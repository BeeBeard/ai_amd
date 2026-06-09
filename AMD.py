#!/var/lib/asterisk/agi-bin/neuro_amd/venv/bin/python
# -*- coding: utf-8 -*-

import os
from asterisk.agi import AGI
from amd.ai_analyze import classify

agi = AGI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "amd/model.pkl")

CHUNK_DURATION_MS = 2000  # 2 сек
MAX_CHUNKS = 4  # Количество попыток

def record_chunk(path_no_ext: str):
    """Записывает 2 секунды аудио"""
    agi.execute(
        "RECORD FILE",
        f"{path_no_ext} wav # {CHUNK_DURATION_MS} 0 s=2"
    )


def main() -> None:

    if not os.path.exists(MODEL_PATH):
        agi.verbose(f"Model not found: {MODEL_PATH}", 1)
        agi.set_variable("AMD_STATUS", "ERROR")
        return

    phone_number = agi.get_variable("PHONE_NUMBER")

    if not phone_number:
        agi.hangup()
        return

    agi.verbose(f"[AMD] START phone:{phone_number}", 1)

    chunk_dir = agi.get_variable("CHUNK_DIR")
    if not chunk_dir:
        agi.hangup()
        return

    machine_score = 0.0

    for i in range(1, MAX_CHUNKS + 1):

        chunk_path_no_ext = os.path.join(chunk_dir, f"chunk_{i}")
        chunk_path = chunk_path_no_ext + ".wav"

        # 🎙 запись 2 секунды
        record_chunk(chunk_path_no_ext)

        if not os.path.exists(chunk_path):
            agi.verbose(f"[ERROR] chunk not found {chunk_path}", 1)
            break

        try:
            decision, conf = classify(chunk_path)

            agi.verbose(f"[CHUNK {i}] {decision} ({conf})", 1)

            # аккумулируем уверенность
            if decision == "MACHINE":
                machine_score += conf
            else:
                machine_score -= conf

            if machine_score > 0.7:
                agi.verbose("[AMD] MACHINE detected → STOP", 1)
                agi.set_variable("AMD_STATUS", "MACHINE")
                return

            if machine_score < -0.7:
                agi.verbose("[AMD] HUMAN detected → STOP", 1)
                agi.set_variable("AMD_STATUS", "HUMAN")
                return

        except Exception as e:
            agi.verbose(f"[ERROR] analyze: {e}", 1)
            agi.set_variable("AMD_STATUS", "ERROR")
            return

        # try:
        #     os.remove(chunk_path)
        # except Exception as e:
        #     agi.verbose(f"[ERROR] remove chunk: {e}", 1)
        #     pass

    # если не определили
    agi.verbose("[AMD] UNKNOWN → default HUMAN", 1)
    agi.set_variable("AMD_STATUS", "HUMAN")


if __name__ == "__main__":
    main()
