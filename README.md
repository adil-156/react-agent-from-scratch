# Multi-Provider ReAct AI Agent from Scratch

A lightweight, framework-free implementation of a **ReAct (Reason + Act)** AI Agent built directly in Python. Rather than relying on high-level abstractions, this project manually orchestrates the core agentic reasoning loop (`Thought → Action → Observation → Final Answer`), integrates live external REST APIs, and supports seamless switching between **Groq** and **Google Gemini** inference providers.

## Key Features
* **Framework-Free ReAct Loop:** Implements deterministic stop-sequence interception (`stop=["Observation:"]`) to prevent LLM hallucination of tool outputs.
* **Multi-Provider Architecture:** Switch between **Groq (`openai/gpt-oss-120b`)** and **Google Gemini (`gemini-2.5-flash`)** via a single environment variable (`LLM_PROVIDER`).
* **Real-Time External Tool Execution:** Integrates the **Open-Meteo Geocoding & Forecast APIs** using Python's standard library (`urllib`) to fetch live global meteorological data without third-party HTTP bloat.
* **Zero Local GPU Overhead:** Designed for resource-constrained environments by offloading inference to cloud APIs.

## Architecture Flow
1. **System Prompting:** Instructs the LLM to reason step-by-step and output structured JSON tool calls.
2. **Stop-Sequence Interception:** Halts token generation immediately before `Observation:` so Python retains execution control.
3. **Live API Execution:** Parses the JSON payload, resolves city coordinates via Open-Meteo Geocoding, and retrieves live weather metrics.
4. **Context Injection:** Appends the verified `Observation` back into the message history until the model synthesizes the `Final Answer`.

## Quickstart Setup

### 1. Clone the Repository
```bash
git clone https://github.com
cd react-agent-from-scratch
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your free API key(s):
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_groq_api_key_here
GEMINI_API_KEY=AIza_your_gemini_api_key_here
```

### 4. Run the Agent
```bash
python agent.py
```

## Verified Live Execution Output
```text
🚀 Running ReAct Agent using provider: [GROQ]

--- Step 1 ---
Question: What is the current live weather in Multan?
Thought: I need to retrieve the current weather for Multan using the get_weather tool.
Action:
```json
{
  "action": "get_weather",
  "action_input": {"location": "Multan"}
}
```
Observation: Live weather in Multan, Pakistan: Temperature 10.3°C, Humidity 81%, Wind Speed 5.8 km/h.

--- Step 2 ---
Thought: I have obtained the live weather data for Multan. I can now provide the answer.

Final Answer: The current live weather in Multan, Pakistan is a temperature of 10.3 °C, humidity of 81 %, and wind speed of 5.8 km/h.
```

## Future Roadmap
* Add multi-tool routing (e.g., Web Search + Mathematical Evaluator).
* Build an interactive Gradio web interface and deploy to Hugging Face Spaces.
