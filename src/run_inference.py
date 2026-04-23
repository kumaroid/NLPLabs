"""
Скрипт отправляет 10 произвольных запросов к запущенному Ollama-серверу,
получает ответы модели и сохраняет отчёт в двух форматах:
- reports/inference_report.md  — Markdown-таблица (запрос | ответ LLM)
- reports/inference_report.csv — CSV-таблица (те же данные)

Использование:
    python src/run_inference.py
    python src/run_inference.py --model qwen2.5:0.5b --host http://localhost:11434
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import requests

# ─── Конфигурация по умолчанию ───────────────────────────────────────────────
DEFAULT_MODEL = "qwen2.5:0.5b"
DEFAULT_HOST  = "http://localhost:11434"
REPORTS_DIR   = Path(__file__).parent.parent / "reports"

# ─── 10 тестовых запросов ────────────────────────────────────────────────────
PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "What is a neural network? One sentence answer.",
    "Write Python factorial function. Code only, max 4 lines.",
    "List the three laws of robotics by Asimov. Brief.",
    "Translate to Russian: Hello, how are you?",
    "Difference between supervised and unsupervised learning. Two sentences.",
    "Name 5 programming languages and their use. One line each.",
    "Big-O notation for binary search? Answer briefly.",
    "What is recursion in programming? One sentence.",
    "What is Docker? One sentence.",
]


def query_ollama(
    prompt: str,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    timeout: int = 120,
) -> str:
    """Отправляет один текстовый запрос на Ollama-сервер и возвращает ответ LLM.

    Args:
        prompt:  Текст запроса к модели.
        model:   Имя модели в формате Ollama (например, 'qwen2.5:0.5b').
        host:    Базовый URL Ollama-сервера (например, 'http://localhost:11434').
        timeout: Таймаут HTTP-запроса в секундах.

    Returns:
        Строка — ответ языковой модели. При ошибке возвращает строку вида
        'ERROR: <сообщение об ошибке>'.

    Raises:
        Не бросает исключений — все ошибки перехватываются и возвращаются
        в виде строки, начинающейся с 'ERROR:'.

    Example:
        >>> response = query_ollama("What is 2+2?")
        >>> print(response)
        '4'
    """
    url = f"{host.rstrip('/')}/api/generate"
    payload = {
        "model":   model,
        "prompt":  prompt,
        "stream":  False,
        "options": {"num_predict": 120, "temperature": 0.3},
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return f"ERROR: Could not connect to Ollama server at {host}. Run 'ollama serve' first."
    except requests.exceptions.Timeout:
        return f"ERROR: Request timed out after {timeout}s."
    except requests.exceptions.HTTPError as exc:
        return f"ERROR: HTTP {exc.response.status_code} — {exc.response.text[:200]}"
    except (KeyError, json.JSONDecodeError) as exc:
        return f"ERROR: Unexpected response format — {exc}"


def run_all(
    prompts: list[str],
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
) -> list[dict]:
    """Прогоняет список запросов через Ollama и собирает результаты.

    Args:
        prompts: Список строк-запросов.
        model:   Имя модели в Ollama.
        host:    URL Ollama-сервера.

    Returns:
        Список словарей с ключами:
            - 'index'    (int)   — порядковый номер запроса (1-based).
            - 'prompt'   (str)   — исходный запрос.
            - 'response' (str)   — ответ LLM.
            - 'elapsed'  (float) — время генерации в секундах.

    Example:
        >>> results = run_all(["What is 1+1?"], model="qwen2.5:0.5b")
        >>> print(results[0]['response'])
        '2'
    """
    results = []
    total = len(prompts)
    for i, prompt in enumerate(prompts, start=1):
        print(f"[{i}/{total}] Запрос: {prompt[:60]}{'...' if len(prompt) > 60 else ''}", flush=True)
        t0 = time.perf_counter()
        response = query_ollama(prompt, model=model, host=host)
        elapsed = round(time.perf_counter() - t0, 2)
        print(f"         Ответ  : {response[:80]}{'...' if len(response) > 80 else ''}")
        print(f"         Время  : {elapsed}s\n")
        results.append({
            "index":    i,
            "prompt":   prompt,
            "response": response,
            "elapsed":  elapsed,
        })
    return results


def save_report(
    results: list[dict],
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    """Сохраняет результаты инференса в Markdown и CSV файлы.

    Markdown-отчёт содержит таблицу с колонками:
        №  |  Запрос к LLM  |  Ответ LLM  |  Время (с)

    CSV-файл содержит те же данные в машиночитаемом формате.

    Args:
        results:     Список словарей, возвращённых функцией run_all().
        reports_dir: Директория для сохранения файлов.

    Returns:
        Кортеж (path_md, path_csv) — пути к созданным файлам.

    Example:
        >>> results = [{"index": 1, "prompt": "Hi", "response": "Hello!", "elapsed": 1.2}]
        >>> md_path, csv_path = save_report(results)
        >>> print(md_path.exists())
        True
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path  = reports_dir / "inference_report.md"
    csv_path = reports_dir / "inference_report.csv"

    # ── Markdown ──────────────────────────────────────────────────────────────
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Отчёт инференса — Qwen2.5:0.5b\n\n")
        f.write("**Сервер:** Ollama  \n")
        f.write("**Модель:** `qwen2.5:0.5b` (Q4_K_M, ~400 МБ)  \n")
        f.write(f"**Запросов:** {len(results)}  \n\n")
        f.write("---\n\n")
        f.write("| № | Запрос к LLM | Ответ LLM | Время (с) |\n")
        f.write("|---|-------------|-----------|----------|\n")
        for r in results:
            # Экранируем символы Markdown в тексте
            prompt_md   = r["prompt"].replace("|", "\\|").replace("\n", " ")
            response_md = r["response"].replace("|", "\\|").replace("\n", " ")
            f.write(f"| {r['index']} | {prompt_md} | {response_md} | {r['elapsed']} |\n")
        avg_time = round(sum(r["elapsed"] for r in results) / len(results), 2)
        f.write(f"\n**Среднее время генерации:** {avg_time} с\n")

    # ── CSV ───────────────────────────────────────────────────────────────────
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "prompt", "response", "elapsed"])
        writer.writeheader()
        writer.writerows(results)

    return md_path, csv_path


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки.

    Returns:
        Namespace с атрибутами:
            - model (str): имя модели Ollama.
            - host  (str): URL сервера Ollama.

    Example:
        >>> args = parse_args()
        >>> print(args.model)
        'qwen2.5:0.5b'
    """
    parser = argparse.ArgumentParser(
        description="Инференс Qwen2.5:0.5b через Ollama HTTP API",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Имя модели в Ollama (например, qwen2.5:0.5b)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Базовый URL Ollama-сервера",
    )
    return parser.parse_args()


def main() -> None:
    """Точка входа: запускает инференс и сохраняет отчёт.

    Алгоритм:
        1. Парсим аргументы CLI.
        2. Проверяем доступность Ollama-сервера.
        3. Прогоняем 10 запросов через run_all().
        4. Сохраняем отчёт через save_report().
        5. Выводим сводку в stdout.

    Example:
        Запуск из корня репозитория::

            python src/run_inference.py
            python src/run_inference.py --model qwen2.5:0.5b --host http://localhost:11434
    """
    args = parse_args()

    print("=" * 60)
    print("  Лабораторная работа 2 — NLP (Оценка: 3)")
    print(f"  Модель : {args.model}")
    print(f"  Сервер : {args.host}")
    print("=" * 60)

    # Проверяем, жив ли сервер
    try:
        ping = requests.get(f"{args.host}/", timeout=5)
        print(f"\nOllama server: {ping.text.strip()[:50]}\n")
    except requests.exceptions.ConnectionError:
        print(f"\nERROR: Ollama сервер недоступен по адресу {args.host}.")
        print("Запустите сервер командой: ollama serve")
        sys.exit(1)

    # Запускаем инференс
    results = run_all(PROMPTS, model=args.model, host=args.host)

    # Сохраняем отчёт
    md_path, csv_path = save_report(results)

    # Итоговый вывод
    print("=" * 60)
    print("  Готово!")
    print(f"  Markdown : {md_path}")
    print(f"  CSV      : {csv_path}")
    avg = round(sum(r["elapsed"] for r in results) / len(results), 2)
    print(f"  Среднее время генерации: {avg}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
