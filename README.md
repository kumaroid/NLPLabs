# NLP
---

## Описание

Инференс языковой модели **Qwen2.5:0.5b** на локальном сервере [Ollama](https://ollama.com/)
Python-скрипт отправляет **10 произвольных запросов** к модели через HTTP API и сохраняет отчёт в двух форматах: Markdown и CSV

---

## Требования

- Python 3.10+
- [Ollama](https://ollama.com/) — локальный сервер для LLM

---

## Установка и запуск

### 1. Установить Ollama

**macOS (Homebrew):**
```bash
brew install ollama
ollama serve &          # фоновый сервер на http://localhost:11434
```

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
```

**Windows:**  
Скачать установщик с [ollama.com/download](https://ollama.com/download).

### 2. Скачать модель

```bash
ollama pull qwen2.5:0.5b
```

Проверка, что модель доступна:
```bash
curl -s http://localhost:11434/api/tags | python3 -m json.tool
```

### 3. Установить Python-зависимости

```bash
cd lab2-nlp
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Запустить инференс

```bash
python src/run_inference.py
```

Дополнительные опции:
```bash
python src/run_inference.py --model qwen2.5:0.5b --host http://localhost:11434
```

После выполнения в папке `reports/` появятся файлы:
- `inference_report.md` — Markdown-таблица (запрос → ответ LLM)
- `inference_report.csv` — CSV для дальнейшей обработки

---

## Пример вывода скрипта

```
============================================================
  Лабораторная работа 2 — NLP (Оценка: 3)
  Модель : qwen2.5:0.5b
  Сервер : http://localhost:11434
============================================================

Ollama server: Ollama is running

[1/10] What is the capital of France? Answer in one word.
         Ответ  : Paris.
         Время  : 5.57s

[2/10] What is a neural network? One sentence answer.
         Ответ  : A neural network is a type of machine learning...
         Время  : 27.21s

...

============================================================
  Готово!
  Markdown : reports/inference_report.md
  CSV      : reports/inference_report.csv
  Среднее время генерации: 21.94s
============================================================
```

---

## Результаты инференса

Полный отчёт: [`reports/inference_report.md`](reports/inference_report.md)

| № | Запрос к LLM | Ответ LLM | Время (с) |
|---|-------------|-----------|----------|
| 1 | What is the capital of France? | Paris. | 5.57 |
| 2 | What is a neural network? | A neural network is a machine learning model that simulates the human brain... | 27.21 |
| 3 | Python factorial function. | `def factorial(n): if n==0: return 1; return n*factorial(n-1)` | 32.36 |
| 4 | Three laws of robotics by Asimov. | 1) Robot may not harm human. 2) Must obey orders. 3) Protect own existence. | 33.45 |
| 5 | Translate: Hello, how are you? | Привет, как дела? | 6.84 |
| 6 | Supervised vs unsupervised learning? | Supervised uses labeled data; unsupervised finds hidden patterns. | 32.00 |
| 7 | 5 programming languages + use. | Python, Java, JS, C++, SQL + use cases. | 32.08 |
| 8 | Big-O for binary search? | O(log n). | 14.64 |
| 9 | What is recursion? | Function that calls itself to solve sub-problems. | 22.32 |
| 10 | What is Docker? | Platform for containerizing applications. | 12.92 |

**Среднее время генерации:** 21.94 с (CPU, без GPU-ускорения)

---

## Модель

**Qwen2.5:0.5b** — самая компактная модель семейства Qwen2.5:
- Параметры: 494M (Q4_K_M квантизация)
- Размер: ~400 МБ
- Контекст: 32K токенов
- Специализация: многоязычный текст, код, рассуждения
- Производитель: Alibaba Cloud / Qwen Team

---

## Воспроизводимость

Все зависимости фиксированы в `requirements.txt`.  
Скрипт идемпотентен — при повторном запуске перезаписывает отчёты.
