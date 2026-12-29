# Запуск проекта Gramota (бэкенд + фронтенд) из Python
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe")
PYTHON_EXE = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")


def wait_http(url: str, timeout_sec: float = 45.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.8)
    return False


def main() -> None:
    print("=" * 60)
    print("  Gramota: запуск бэкенда (8000) и фронтенда (5173)")
    print("=" * 60)

    env = os.environ.copy()
    env.setdefault("HF_HOME", os.path.join(BACKEND_DIR, "cache", "hf"))
    env.setdefault("OLLAMA_MODELS", r"D:\ollama_new\models")

    creation_flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
    backend_cmd = [
        PYTHON_EXE,
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    print("[*] Запуск бэкенда на http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=BACKEND_DIR,
        env=env,
        creationflags=creation_flags,
    )

    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    frontend_cmd = [npm_cmd, "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173"]
    print("[*] Запуск фронтенда на http://127.0.0.1:5173 ...")
    frontend_proc = subprocess.Popen(
        frontend_cmd,
        cwd=FRONTEND_DIR,
        env=env,
        creationflags=creation_flags,
    )

    print("[*] Ожидание готовности словарного индекса (1.54M слов) и Vite...")
    ok_back = wait_http("http://127.0.0.1:8000/", timeout_sec=120.0)
    ok_front = wait_http("http://127.0.0.1:5173/", timeout_sec=30.0)

    if ok_back and ok_front:
        print("[OK] Оба сервера готовы! Открываю http://127.0.0.1:5173 ...")
        webbrowser.open("http://127.0.0.1:5173")
    else:
        print(f"[!] Таймаут ожидания (backend={ok_back}, frontend={ok_front}). Проверьте окна консолей.")

    print("\nДля остановки нажмите Ctrl+C в этом окне или закройте открывшиеся консоли.")
    try:
        backend_proc.wait()
    except KeyboardInterrupt:
        backend_proc.terminate()
        frontend_proc.terminate()


if __name__ == "__main__":
    main()
