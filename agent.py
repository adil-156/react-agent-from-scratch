"""
Multi-Provider ReAct AI Agent from Scratch (Groq + Google Gemini).
Integrates multiple live tools (Weather, Calculator, Web Search) inside a
manual Thought -> Action -> Observation reasoning loop with anti-hallucination guardrails.
"""

import ast
import json
import operator
import os
import re
import urllib.parse
import urllib.request
from dotenv import load_dotenv
from groq import Groq
from google import genai
from google.genai import types

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower().strip()

FENCE = "`" * 3

SYSTEM_PROMPT = f"""Answer the following questions as best you can. You have access to the following tools:

1. get_weather: Get real-time current weather for any city in the world.
   - arguments: {{"location": "string"}}

2. calculate: Evaluate a mathematical expression safely (e.g., "25 * 4 + 10", "(30 * 9/5) + 32").
   - arguments: {{"expression": "string"}}

3. web_search: Search Wikipedia/Web for general knowledge, facts, or summaries about people, places, or topics.
   - arguments: {{"query": "string"}}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action:
{FENCE}json
{{
  "action": "tool_name",
  "action_input": {{"arg_name": "value"}}
}}
{FENCE}
Observation: the result of the action
... (this Thought/Action/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

CRITICAL RULES:
- Execute ONLY ONE tool per step.
- NEVER guess real-time data; ALWAYS call the appropriate tool first.
- NEVER write "Observation" or "Observation 1" yourself; always wait for the system to provide it.

Begin!
"""


def get_weather(location: str) -> str:
    """Fetches real-time weather data using Open-Meteo Geocoding & Forecast APIs."""
    headers = {"User-Agent": "Mozilla/5.0 (ReAct-Agent-Portfolio/1.0)"}
    try:
        encoded_city = urllib.parse.quote(location.strip())
        geo_host = "geocoding-api." + "open-meteo.com"
        geo_url = f"https://{geo_host}/v1/search?name={encoded_city}&count=1&language=en&format=json"

        geo_req = urllib.request.Request(geo_url, headers=headers)
        with urllib.request.urlopen(geo_req, timeout=10) as res:
            geo_data = json.loads(res.read().decode("utf-8"))

        if not geo_data.get("results"):
            return f"Error: Could not find coordinates for '{location}'."

        place = geo_data["results"][0]
        lat, lon = place["latitude"], place["longitude"]
        resolved_name = f"{place['name']}, {place.get('country', '')}"

        weather_host = "api." + "open-meteo.com"
        weather_url = (
            f"https://{weather_host}/v1/forecast?latitude={lat}&longitude={lon}"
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


def calculate(expression: str) -> str:
    """Safely evaluates basic arithmetic expressions without unsafe eval()."""
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](_eval(node.left), _eval(node.right))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](_eval(node.operand))
        else:
            raise ValueError("Unsupported mathematical operation")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval(tree.body)
        return f"Result: {round(result, 4)}"
    except Exception as exc:
        return f"Calculation error: {exc}"


def web_search(query: str) -> str:
    """Searches Wikipedia MediaWiki API for matching articles and returns live extracts."""
    headers = {"User-Agent": "Mozilla/5.0 (ReAct-Agent-Portfolio/1.0)"}
    try:
        encoded_query = urllib.parse.quote(query.strip())
        wiki_host = "en." + "wikipedia.org"
        search_url = (
            f"https://{wiki_host}/w/api.php?action=query&list=search"
            f"&srsearch={encoded_query}&srlimit=1&format=json"
        )
        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as res:
            search_data = json.loads(res.read().decode("utf-8"))

        results = search_data.get("query", {}).get("search", [])
        if not results:
            return f"No search results found for '{query}'."

        top_title = urllib.parse.quote(results[0]["title"].replace(" ", "_"))
        summary_url = f"https://{wiki_host}/api/rest_v1/page/summary/{top_title}"
        sum_req = urllib.request.Request(summary_url, headers=headers)
        with urllib.request.urlopen(sum_req, timeout=10) as res:
            sum_data = json.loads(res.read().decode("utf-8"))

        extract = sum_data.get("extract", "")
        if extract:
            return f"Search Result ({sum_data.get('title', query)}): {extract}"
        return f"No summary text available for '{query}'."
    except Exception as exc:
        return f"Search API error: {exc}"


TOOLS = {
    "get_weather": get_weather,
    "calculate": calculate,
    "web_search": web_search,
}


def call_llm(messages: list[dict]) -> str:
    """Unified wrapper to call either Groq or Google Gemini with stop sequences."""
    stop_tokens = ["Observation:", "Observation 1", "\nObservation"]

    if PROVIDER == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Please set your real GROQ_API_KEY in .env")
        client = Groq(api_key=api_key)
        for _ in range(2):
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=messages,
                tool_choice="none",
                stop=stop_tokens,
                max_tokens=800,
                temperature=0.1,
            )
            content = (response.choices[0].message.content or "").strip()
            if content:
                return content
        return ""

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
                stop_sequences=stop_tokens,
                temperature=0.1,
                max_output_tokens=800,
            ),
        )
        return (response.text or "").strip()

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {PROVIDER}. Use 'groq' or 'gemini'."
        )


def parse_action(llm_output: str) -> tuple[str | None, dict | None]:
    """Extracts the JSON action block from the LLM's response."""
    pattern = rf"{FENCE}json\s*(\{{.*?\}})\s*{FENCE}"
    match = re.search(pattern, llm_output, re.DOTALL)
    if not match:
        return None, None
    try:
        payload = json.loads(match.group(1))
        return payload.get("action"), payload.get("action_input", {})
    except json.JSONDecodeError:
        return None, None


def run_agent(user_query: str, max_steps: int = 8) -> str:
    """Executes the ReAct reasoning loop until Final Answer is reached."""
    print(f"🚀 Running ReAct Agent using provider: [{PROVIDER.upper()}]")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {user_query}"},
    ]
    tools_used = 0

    for step in range(1, max_steps + 1):
        print(f"\n--- Step {step} ---")
        assistant_reply = call_llm(messages)
        print(assistant_reply)

        if "Final Answer:" in assistant_reply:
            if tools_used == 0:
                messages.append({"role": "assistant", "content": assistant_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": "Observation: Error! You have NOT called any tool yet. Do NOT guess live data. Use get_weather, calculate, or web_search first.",
                    }
                )
                continue
            return assistant_reply.split("Final Answer:")[-1].strip()

        action_name, action_args = parse_action(assistant_reply)
        if action_name and action_name in TOOLS:
            tools_used += 1
            observation = TOOLS[action_name](**action_args)
            print(f"Observation: {observation}")
            messages.append({"role": "assistant", "content": assistant_reply})
            messages.append({"role": "user", "content": f"Observation: {observation}"})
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
    query = (
        "What is the current temperature in Multan? Convert that temperature to Fahrenheit, "
        "and also tell me a brief summary of what Multan is famous for."
    )
    final_answer = run_agent(query)
    print(f"\n✅ Final Output:\n{final_answer}")
