# Multi-Tool ReAct Agent in Python

A lightweight, framework-free **ReAct (Reason + Act)** AI agent built in pure Python. It runs a manual `Thought -> Action -> Observation` loop, supports switching between **Groq** and **Google Gemini**, and routes across three live tools without third-party agent libraries.

## Built-In Tools

- **`get_weather`**: Fetches current temperature, humidity, and wind speed via Open-Meteo APIs.
- **`calculate`**: Evaluates math expressions safely using Python's `ast` module.
- **`web_search`**: Retrieves factual summaries from the Wikipedia MediaWiki API.

## Setup & Usage

1. **Create & activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure `.env`:** Copy `.env.example` to `.env`, set `LLM_PROVIDER` (`groq` or `gemini`), and add your API key.
4. **Run the agent:**
   ```bash
   python agent.py
   ```
