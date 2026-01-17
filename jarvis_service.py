from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pyttsx3
import requests
import sounddevice as sd
from vosk import KaldiRecognizer, Model

WAKE_WORDS = ("джарвис", "jarvis")
SAMPLE_RATE = 16000
BLOCK_SIZE = 8000
COMMAND_TIMEOUT = 4.5
MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip"
MODEL_FOLDER_NAME = "vosk-model-small-ru-0.22"
NEURO_API_URL = os.getenv("NEURO_API_URL", "https://neuroapi.host/v1/chat/completions")
DEFAULT_MODEL_NAME = os.getenv("NEURO_MODEL_NAME", "gpt-4o-mini")
DEFAULT_API_KEY = os.getenv("NEURO_API_KEY") or os.getenv("NEUROAPI_KEY") or "ВАШ КЛЮЧИК"
PROMPT_TEMPLATE = (
    "Ты — голосовой ассистент Джарвис. Ты работаешь на Windows, умеешь отвечать на вопросы "
    "и отдавать одиночные команды PowerShell. Если от пользователя требуется действие, "
    "верни ответ в формате:\n"
    "TASK:execute\n"
    "COMMAND:<powershell>\n\n"
    "Если нужен лишь текст, верни:\n"
    "TASK:answer\n"
    "TEXT:<короткий ответ>\n\n"
    "Никаких пояснений, комментариев или форматирования помимо указанной схемы."
)


def ensure_model(model_path: Path) -> Path:
    if model_path.exists():
        return model_path

    target_dir = model_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / f"{MODEL_FOLDER_NAME}.zip"
    print("[Jarvis] Скачиваю модель распознавания речи…")
    with requests.get(MODEL_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        chunk = 8192
        with open(zip_path, "wb") as file:
            for data in response.iter_content(chunk_size=chunk):
                if not data:
                    continue
                file.write(data)
                downloaded += len(data)
                if total:
                    percent = downloaded * 100 // total
                    print(f"[Jarvis] Загрузка модели: {percent}%", end="\r", flush=True)
    print("\n[Jarvis] Распаковываю модель…")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_dir)
    zip_path.unlink(missing_ok=True)
    print("[Jarvis] Модель готова.")
    return model_path


def speak(engine: pyttsx3.engine.Engine, text: str) -> None:
    if not text:
        return
    engine.say(text)
    engine.runAndWait()


def parse_model_response(raw_text: str) -> dict:
    result = {"task": "answer", "text": raw_text.strip()}
    text_parts = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("TASK:"):
            task_value = line.split(":", 1)[1].strip().lower()
            if task_value in {"execute", "answer"}:
                result["task"] = task_value
            continue
        if upper.startswith("COMMAND:"):
            result["command"] = line.split(":", 1)[1].strip()
            continue
        if upper.startswith("TEXT:"):
            text_parts.append(line.split(":", 1)[1].strip())
        else:
            text_parts.append(line)
    if text_parts:
        result["text"] = " ".join(text_parts).strip()
    return result


def find_wake_word(text: str) -> int:
    for word in WAKE_WORDS:
        idx = text.find(word)
        if idx != -1:
            return idx + len(word)
    return -1


class JarvisService:
    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parent
        self.model_path = self.project_root / "models" / MODEL_FOLDER_NAME
        self.audio_queue: "queue.Queue[bytes]" = queue.Queue()
        self.recognizer: KaldiRecognizer | None = None
        self.session = requests.Session()
        self.tts = pyttsx3.init()
        self.tts.setProperty("rate", 185)
        self.wake_detected = False
        self.command_chunks: list[str] = []
        self.last_activity = 0.0

    def prepare(self) -> None:
        ensure_model(self.model_path)
        print("[Jarvis] Загружаю офлайн-модель Vosk…")
        model = Model(str(self.model_path))
        self.recognizer = KaldiRecognizer(model, SAMPLE_RATE)
        self.recognizer.SetWords(True)
        print("[Jarvis] Голосовой ассистент готов. Скажите 'Джарвис'.")

    def audio_callback(self, indata, frames, time_info, status):  # type: ignore[override]
        if status:
            print(f"[Jarvis] Статус аудио: {status}")
        self.audio_queue.put(bytes(indata))

    def start(self) -> None:
        if not DEFAULT_API_KEY:
            print("[Jarvis] Не указан ключ NEURO_API_KEY.")
            sys.exit(1)
        self.prepare()
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="int16",
            channels=1,
            callback=self.audio_callback,
        ):
            try:
                while True:
                    data = self.audio_queue.get()
                    if self.recognizer is None:
                        continue
                    if self.recognizer.AcceptWaveform(data):
                        result = json.loads(self.recognizer.Result())
                        text = result.get("text", "").strip()
                        self.handle_transcript(text)
                    else:
                        partial = json.loads(self.recognizer.PartialResult()).get("partial", "").strip()
                        self.handle_partial(partial)
                    self.maybe_finalize()
            except KeyboardInterrupt:
                print("\n[Jarvis] Завершение работы.")

    def handle_partial(self, text: str) -> None:
        if text and not self.wake_detected:
            idx = find_wake_word(text.lower())
            if idx != -1:
                self.activate_wake(text[idx:].strip())

    def handle_transcript(self, text: str) -> None:
        if not text:
            return
        lower = text.lower()
        if not self.wake_detected:
            idx = find_wake_word(lower)
            if idx != -1:
                remainder = lower[idx:].strip()
                self.activate_wake(remainder)
            return
        self.command_chunks.append(lower)
        self.last_activity = time.time()

    def activate_wake(self, remainder: str) -> None:
        self.wake_detected = True
        self.command_chunks.clear()
        self.last_activity = time.time()
        print("[Jarvis] Слушаю команду…")
        if remainder:
            self.command_chunks.append(remainder)

    def maybe_finalize(self) -> None:
        if not self.wake_detected:
            return
        now = time.time()
        if now - self.last_activity < COMMAND_TIMEOUT:
            return
        self.wake_detected = False
        command_text = " ".join(self.command_chunks).strip()
        self.command_chunks.clear()
        if not command_text:
            speak(self.tts, "Скажите команду после обращения ко мне.")
            return
        print(f"[Jarvis] Получена команда: {command_text}")
        self.process_command(command_text)

    def process_command(self, command_text: str) -> None:
        parsed = self.call_model(command_text)
        if not parsed:
            return
        task = parsed.get("task", "answer")
        if task == "execute" and parsed.get("command"):
            self.run_shell_command(parsed["command"], parsed.get("text"))
        else:
            text = parsed.get("text") or command_text
            print(f"[Jarvis] Ответ: {text}")
            speak(self.tts, text)

    def call_model(self, command_text: str) -> dict | None:
        payload = {
            "model": DEFAULT_MODEL_NAME,
            "messages": [
                {"role": "system", "content": PROMPT_TEMPLATE},
                {"role": "user", "content": command_text},
            ],
            "temperature": 0.1,
        }
        try:
            response = self.session.post(
                NEURO_API_URL,
                headers={
                    "Authorization": f"Bearer {DEFAULT_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=60,
            )
        except requests.RequestException as exc:
            print(f"[Jarvis] Ошибка сети при обращении к нейроAPI: {exc}")
            speak(self.tts, "Не удалось связаться с моделью.")
            return None

        if response.status_code >= 400:
            print(f"[Jarvis] Неверный статус {response.status_code}: {response.text}")
            speak(self.tts, "Модель вернула ошибку.")
            return None

        try:
            data = response.json()
        except ValueError as exc:
            print(f"[Jarvis] Не удалось разобрать ответ модели: {exc}. Тело: {response.text[:200]}")
            speak(self.tts, "Ответ модели повреждён.")
            return None

        error = data.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else str(error)
            print(f"[Jarvis] Модель ответила ошибкой: {message}")
            speak(self.tts, "Модель недоступна.")
            return None

        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if not content:
            print("[Jarvis] Пустой ответ от модели.")
            speak(self.tts, "Ответ не получен.")
            return None

        return parse_model_response(content)

    def run_shell_command(self, command: str, text: str | None) -> None:
        print(f"[Jarvis] Выполняю: {command}")
        try:
            completed = subprocess.run(
                ["powershell.exe", "-NoLogo", "-Command", command],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except Exception as exc:
            print(f"[Jarvis] Ошибка выполнения команды: {exc}")
            speak(self.tts, "Команда не выполнилась.")
            return

        output = completed.stdout.strip()
        error = completed.stderr.strip()
        if completed.returncode == 0:
            if text:
                print(f"[Jarvis] Комментарий: {text}")
            if output:
                print(f"[Jarvis] Результат:\n{output}")
            speak(self.tts, text or "Готово")
        else:
            print(f"[Jarvis] Ошибка команды ({completed.returncode}): {error or output}")
            speak(self.tts, "Команда завершилась с ошибкой.")


if __name__ == "__main__":
    service = JarvisService()
    service.start()
