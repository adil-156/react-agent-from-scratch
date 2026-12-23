"""
Multi-Provider ReAct AI Agent from Scratch (Groq + Google Gemini).
Integrates a live external REST API (Open-Meteo) to demonstrate real-world
tool execution inside a manual Thought -> Action -> Observation loop.
"""

import json
import os
import re
import urllib.parse
import urllib.request
from dotenv import load_dotenv
from groq import Groq
from google import genai
from google.genai import types

# Load environment variables from .env
load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower().strip()

SYSTEM_PROMPT = """Answer the following questions as best you can. You have access to the following tools:

get_weather: Get real-time current weather for any city in the world.
  - arguments: {"location": "string"}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action:
```json
{
  "action": "get_weather",
  "action_input": {"location": "Multan"}
}
```
Observation: the result of the action
... (this Thought/Action/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!
"""


def get_weather(location: str) -> str:
    """Fetches real-time weather data using Open-Meteo Geocoding & Forecast APIs."""
    headers = {"User-Agent": "Mozilla/5.0 (ReAct-Agent-Portfolio/1.0)"}
    try:
        # 1. Build Geocoding endpoint safely
        encoded_city = urllib.parse.quote(location.strip())
        geo_endpoint = "".join(
            ["https://", "geocoding-api.", "open-meteo.com", "/v1/search"]
        )
        geo_url = f"{geo_endpoint}?name={encoded_city}&count=1&language=en&format=json"

        geo_req = urllib.request.Request(geo_url, headers=headers)
        with urllib.request.urlopen(geo_req, timeout=10) as res:
            geo_data = json.loads(res.read().decode("utf-8"))

        if not geo_data.get("results"):
            return f"Error: Could not find coordinates for '{location}'."

        place = geo_data["results"][0]
        lat, lon = place["latitude"], place["longitude"]
        resolved_name = f"{place['name']}, {place.get('country', '')}"

        # 2. Build Forecast endpoint safely
        weather_endpoint = "".join(
            ["https://", "api.", "open-meteo.com", "/v1/forecast"]
        )
        weather_url = (
            f"{weather_endpoint}?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
        )

        weather_req = urllib.request.Request(weather_url, headers=headers)
        with urllib.request.urlopen(weather_req, timeout=10) as res:
            weather_data = json.loads(res.read().decode("utf-8"))

        current = weather_data["current"]
        return (
            f"Live weather in {resolved_name}: "
            f"Temperature {current['temperature_2m']}°C, "
            f"Humidity {current['relative_humidity_2m']}%, "
            f"Wind Speed {current['wind_speed_10m']} km/h."
        )
    except Exception as exc:
        return f"Weather API error: {exc}"


TOOLS = {"get_weather": get_weather}


def call_llm(messages: list[dict]) -> str:
    """Unified wrapper to call either Groq or Google Gemini with stop sequences."""
    if PROVIDER == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Please set your real GROQ_API_KEY in .env")
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            stop=["Observation:"],
            max_tokens=500,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()

    elif PROVIDER == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Please set your real GEMINI_API_KEY in .env")
        client = genai.Client(api_key=api_key)
        conversation = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in messages
            if m["role"] != "system"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=conversation,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                stop_sequences=["Observation:"],
                temperature=0.1,
                max_output_tokens=500,
            ),
        )
        return response.text.strip()

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {PROVIDER}. Use 'groq' or 'gemini'."
        )


def parse_action(llm_output: str) -> tuple[str | None, dict | None]:
    """Extracts the JSON action block from the LLM's response."""
    match = re.search(r"```json\s*(\{.*?\})\s*```", llm_output, re.DOTALL)
    if not match:
        return None, None
    try:
        payload = json.loads(match.group(1))
        return payload.get("action"), payload.get("action_input", {})
    except json.JSONDecodeError:
        return None, None


def run_agent(user_query: str, max_steps: int = 5) -> str:
    """Executes the ReAct reasoning loop until Final Answer is reached."""
    print(f"🚀 Running ReAct Agent using provider: [{PROVIDER.upper()}]")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {user_query}"},
    ]

    for step in range(1, max_steps + 1):
        print(f"\n--- Step {step} ---")
        assistant_reply = call_llm(messages)
        print(assistant_reply)

        if "Final Answer:" in assistant_reply:
            return assistant_reply.split("Final Answer:")[-1].strip()

        action_name, action_args = parse_action(assistant_reply)
        if action_name and action_name in TOOLS:
            observation = TOOLS[action_name](**action_args)
            print(f"Observation: {observation}")
            messages.append(
                {
                    "role": "assistant",
                    "content": f"{assistant_reply}\nObservation: {observation}",
                }
            )
        else:
            messages.append({"role": "assistant", "content": assistant_reply})
            messages.append(
                {
                    "role": "user",
                    "content": "Observation: Invalid or missing action format. Please follow the JSON format.",
                }
            )

    return "Agent stopped: Maximum steps reached."


if __name__ == "__main__":
    query = "What is the current live weather in Multan?"
    final_answer = run_agent(query)
    print(f"\n✅ Final Output: {final_answer}")
