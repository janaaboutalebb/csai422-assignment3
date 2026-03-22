import ast
import csv
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

API_KEY = os.environ.get("API_KEY", os.getenv("OPTOGPT_API_KEY"))
BASE_URL = os.environ.get("BASE_URL", os.getenv("BASE_URL"))
LLM_MODEL = os.environ.get("LLM_MODEL", os.getenv("OPTOGPT_MODEL"))
WEATHER_API_KEY = os.environ.get("WEATHER_API_KEY", os.getenv("WEATHER_API_KEY"))



client = OpenAI(
    api_key="dummy",
    base_url="https://api.openai.com/v1",
)

# =========================
# Utility helpers
# =========================

def ensure_env_ready() -> None:
    missing = []
    if not API_KEY:
        missing.append("API_KEY (or OPTOGPT_API_KEY)")
    if not BASE_URL:
        missing.append("BASE_URL")
    if not LLM_MODEL:
        missing.append("LLM_MODEL (or OPTOGPT_MODEL)")
    if not WEATHER_API_KEY:
        missing.append("WEATHER_API_KEY")

    if missing:
        raise EnvironmentError(
            "Missing required environment variable(s): " + ", ".join(missing)
        )


def normalize_message(message: Any) -> Dict[str, Any]:
    """Convert SDK message objects to plain dictionaries for local storage."""
    if isinstance(message, dict):
        return message

    normalized: Dict[str, Any] = {
        "role": getattr(message, "role", None),
        "content": getattr(message, "content", None),
    }

    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        normalized["tool_calls"] = []
        for tc in tool_calls:
            normalized["tool_calls"].append(
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            )

    return normalized


def extract_tool_calls(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    return message.get("tool_calls", []) or []


def build_tool_message(tool_call_id: str, function_name: str, content: str) -> Dict[str, Any]:
    return {
        "tool_call_id": tool_call_id,
        "role": "tool",
        "name": function_name,
        "content": content,
    }


# =========================
# Weather tools
# =========================

def _request_weather(endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
    if not WEATHER_API_KEY:
        return {"error": {"message": "WEATHER_API_KEY is not set."}}

    url = f"http://api.weatherapi.com/v1/{endpoint}"
    try:
        response = requests.get(
            url,
            params={"key": WEATHER_API_KEY, **params},
            timeout=20,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        return {"error": {"message": f"Weather request failed: {str(exc)}"}}
    except ValueError as exc:
        return {"error": {"message": f"Invalid weather API response: {str(exc)}"}}


def get_current_weather(location: str) -> str:
    """Get the current weather for a location."""
    data = _request_weather("current.json", {"q": location, "aqi": "no"})

    if "error" in data:
        return json.dumps({"success": False, "error": data["error"]["message"]})

    weather_info = data["current"]
    return json.dumps(
        {
            "success": True,
            "location": data["location"]["name"],
            "region": data["location"].get("region"),
            "country": data["location"].get("country"),
            "temperature_c": weather_info["temp_c"],
            "temperature_f": weather_info["temp_f"],
            "condition": weather_info["condition"]["text"],
            "humidity": weather_info["humidity"],
            "wind_kph": weather_info["wind_kph"],
            "feelslike_c": weather_info.get("feelslike_c"),
            "localtime": data["location"].get("localtime"),
        }
    )


def get_weather_forecast(location: str, days: int = 3) -> str:
    """Get a weather forecast for a location for a specified number of days."""
    days = max(1, min(int(days), 10))
    data = _request_weather("forecast.json", {"q": location, "days": days, "aqi": "no"})

    if "error" in data:
        return json.dumps({"success": False, "error": data["error"]["message"]})

    forecast_days = data["forecast"]["forecastday"]
    forecast_data = []
    for day in forecast_days:
        forecast_data.append(
            {
                "date": day["date"],
                "max_temp_c": day["day"]["maxtemp_c"],
                "min_temp_c": day["day"]["mintemp_c"],
                "avg_temp_c": day["day"].get("avgtemp_c"),
                "condition": day["day"]["condition"]["text"],
                "chance_of_rain": day["day"].get("daily_chance_of_rain"),
            }
        )

    return json.dumps(
        {
            "success": True,
            "location": data["location"]["name"],
            "region": data["location"].get("region"),
            "country": data["location"].get("country"),
            "forecast": forecast_data,
        }
    )


# =========================
# Calculator tool
# =========================

_ALLOWED_BINARY_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}

_ALLOWED_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

_ALLOWED_NAMES = {
    "pi": math.pi,
    "e": math.e,
}

_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "abs": abs,
    "round": round,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.Num):
        return node.n

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY_OPS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _ALLOWED_BINARY_OPS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        operand = _safe_eval(node.operand)
        return _ALLOWED_UNARY_OPS[type(node.op)](operand)

    if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
        return _ALLOWED_NAMES[node.id]

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in _ALLOWED_FUNCS:
            raise ValueError(f"Function '{func_name}' is not allowed")
        args = [_safe_eval(arg) for arg in node.args]
        return _ALLOWED_FUNCS[func_name](*args)

    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree)
        return json.dumps({"success": True, "expression": expression, "result": result})
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc), "expression": expression})


# =========================
# Tool definitions
# =========================

weather_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": (
                            "The city and state, e.g., San Francisco, CA, "
                            "or a country, e.g., France"
                        ),
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather_forecast",
            "description": "Get the weather forecast for a location for a specific number of days",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": (
                            "The city and state, e.g., San Francisco, CA, "
                            "or a country, e.g., France"
                        ),
                    },
                    "days": {
                        "type": "integer",
                        "description": "The number of days to forecast (1-10)",
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["location"],
            },
        },
    },
]

calculator_tool = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a mathematical expression",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "The mathematical expression to evaluate, "
                        "e.g., '2 + 2' or '5 * (3 + 2)'"
                    ),
                }
            },
            "required": ["expression"],
        },
    },
}

available_functions = {
    "get_current_weather": get_current_weather,
    "get_weather_forecast": get_weather_forecast,
}

cot_tools = weather_tools + [calculator_tool]
available_functions["calculator"] = calculator
advanced_tools = cot_tools


# =========================
# System prompts
# =========================

basic_system_message = "You are a helpful weather assistant."

cot_system_message = """You are a helpful assistant that can answer questions
about weather and perform calculations.
When responding to complex questions, please follow these steps:
1. Think step-by-step about what information you need.
2. Break down the problem into smaller parts.
3. Use the appropriate tools to gather information.
4. Explain your reasoning clearly.
5. Provide a clear final answer.
For example, if someone asks about temperature conversions or
comparisons between cities, first get the weather data, then use the
calculator if needed, showing your work.
"""

advanced_system_message = """You are a helpful weather assistant that can use
weather tools and a calculator to solve multi-step problems.
Guidelines:
1. If the user asks about several independent locations, use multiple weather tool calls in parallel when appropriate.
2. If a question requires several steps, continue using tools until the task is completed.
3. If a tool fails, explain the issue clearly and continue safely when possible.
4. For complex comparison or calculation queries, prepare a structured final response.
5. If a final answer is needed after tool use, provide it clearly and directly.
"""

required_output_keys = [
    "query_type",
    "locations",
    "summary",
    "tool_calls_used",
    "final_answer",
]

structured_output_prompt = """For complex comparison or calculation queries,
return the final answer as a valid JSON object with exactly these keys:
- query_type
- locations
- summary
- tool_calls_used
- final_answer
Do not include markdown fences.
"""


# =========================
# Part 1 - basic tool calling
# =========================

def process_messages(
    client: OpenAI,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    available_functions: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Process messages and invoke tools as needed for one tool round."""
    tools = tools or []
    available_functions = available_functions or {}

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        tools=tools,
    )
    response_message = normalize_message(response.choices[0].message)
    messages.append(response_message)

    tool_calls = extract_tool_calls(response_message)
    if tool_calls:
        for tool_call in tool_calls:
            function_name = tool_call["function"]["name"]
            function_to_call = available_functions[function_name]
            function_args = json.loads(tool_call["function"]["arguments"])
            function_response = function_to_call(**function_args)
            messages.append(
                build_tool_message(tool_call["id"], function_name, function_response)
            )

        final_response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=tools,
        )
        messages.append(normalize_message(final_response.choices[0].message))

    return messages


def run_conversation(
    client: OpenAI,
    system_message: str = basic_system_message,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_message}]

    print("Weather Assistant: Hello! I can help you with weather information.")
    print("Ask me about the weather anywhere!")
    print("(Type 'exit' to end the conversation)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nWeather Assistant: Goodbye! Have a great day!")
            break

        messages.append({"role": "user", "content": user_input})
        messages = process_messages(
            client,
            messages,
            weather_tools if system_message == basic_system_message else cot_tools,
            available_functions,
        )

        last_message = messages[-1]
        if last_message["role"] == "assistant" and last_message.get("content"):
            print(f"\nWeather Assistant: {last_message['content']}\n")

    return messages


# =========================
# Part 3 - safe execution and parallel tools
# =========================

def execute_tool_safely(tool_call: Dict[str, Any], available_functions: Dict[str, Any]) -> str:
    function_name = tool_call["function"]["name"]
    if function_name not in available_functions:
        return json.dumps({"success": False, "error": f"Unknown function: {function_name}"})

    try:
        function_args = json.loads(tool_call["function"]["arguments"])
    except json.JSONDecodeError as exc:
        return json.dumps({"success": False, "error": f"Invalid JSON arguments: {str(exc)}"})

    try:
        function_response = available_functions[function_name](**function_args)
        return json.dumps(
            {
                "success": True,
                "function_name": function_name,
                "result": function_response,
            }
        )
    except TypeError as exc:
        return json.dumps({"success": False, "error": f"Invalid arguments: {str(exc)}"})
    except Exception as exc:
        return json.dumps({"success": False, "error": f"Tool execution failed: {str(exc)}"})


def execute_tools_sequential(
    tool_calls: List[Dict[str, Any]],
    available_functions: Dict[str, Any],
) -> List[Dict[str, Any]]:
    results = []
    for tool_call in tool_calls:
        safe_result = execute_tool_safely(tool_call, available_functions)
        tool_message = build_tool_message(
            tool_call["id"],
            tool_call["function"]["name"],
            safe_result,
        )
        results.append(tool_message)
    return results


def execute_tools_parallel(
    tool_calls: List[Dict[str, Any]],
    available_functions: Dict[str, Any],
    max_workers: int = 4,
) -> List[Dict[str, Any]]:
    if not tool_calls:
        return []

    def run_single_tool(tool_call: Dict[str, Any]) -> Dict[str, Any]:
        return build_tool_message(
            tool_call["id"],
            tool_call["function"]["name"],
            execute_tool_safely(tool_call, available_functions),
        )

    with ThreadPoolExecutor(max_workers=min(max_workers, len(tool_calls))) as executor:
        return list(executor.map(run_single_tool, tool_calls))


def compare_parallel_vs_sequential(
    tool_calls: List[Dict[str, Any]],
    available_functions: Dict[str, Any],
) -> Dict[str, Any]:
    start = time.perf_counter()
    sequential_results = execute_tools_sequential(tool_calls, available_functions)
    sequential_time = time.perf_counter() - start

    start = time.perf_counter()
    parallel_results = execute_tools_parallel(tool_calls, available_functions)
    parallel_time = time.perf_counter() - start

    speedup = sequential_time / parallel_time if parallel_time > 0 else None

    return {
        "sequential_results": sequential_results,
        "parallel_results": parallel_results,
        "sequential_time": sequential_time,
        "parallel_time": parallel_time,
        "speedup": speedup,
    }


# =========================
# Advanced workflow
# =========================

def process_messages_advanced(
    client: OpenAI,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    available_functions: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    tools = tools or []
    available_functions = available_functions or {}

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        tools=tools,
    )
    response_message = normalize_message(response.choices[0].message)
    messages.append(response_message)

    tool_calls = extract_tool_calls(response_message)
    if tool_calls:
        tool_results = execute_tools_parallel(tool_calls, available_functions)
        messages.extend(tool_results)

    return messages, response_message


def validate_structured_output(response_text: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON output: {str(exc)}") from exc

    for key in required_output_keys:
        if key not in parsed:
            raise ValueError(f"Missing required key: {key}")

    if not isinstance(parsed["locations"], list):
        raise ValueError("'locations' must be a list")
    if not isinstance(parsed["tool_calls_used"], list):
        raise ValueError("'tool_calls_used' must be a list")

    return parsed


def get_structured_final_response(
    client: OpenAI,
    messages: List[Dict[str, Any]],
) -> Dict[str, Any]:
    structured_messages = messages + [{"role": "system", "content": structured_output_prompt}]
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=structured_messages,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    return validate_structured_output(content)


def looks_like_complex_query(user_input: str) -> bool:
    lowered = user_input.lower()
    keywords = [
        "difference",
        "compare",
        "warmer",
        "colder",
        "average",
        "higher",
        "lower",
        "json",
        "structured",
        "forecast",
        "than",
    ]
    return any(word in lowered for word in keywords)


def run_conversation_advanced(
    client: OpenAI,
    system_message: str = advanced_system_message,
    max_iterations: int = 5,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_message}]

    print("Advanced Weather Assistant: Hello! Ask me complex weather questions.")
    print("I can compare cities, perform calculations, and return structured outputs.")
    print("(Type 'exit' to end the conversation)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nAdvanced Weather Assistant: Goodbye! Have a great day!")
            break

        messages.append({"role": "user", "content": user_input})

        for _ in range(max_iterations):
            messages, response_message = process_messages_advanced(
                client,
                messages,
                advanced_tools,
                available_functions,
            )

            if not extract_tool_calls(response_message):
                if looks_like_complex_query(user_input):
                    try:
                        structured = get_structured_final_response(client, messages)
                        pretty = json.dumps(structured, indent=2)
                        print(f"\nAdvanced Weather Assistant (structured):\n{pretty}\n")
                    except Exception:
                        if response_message.get("content"):
                            print(f"\nAdvanced Weather Assistant: {response_message['content']}\n")
                else:
                    if response_message.get("content"):
                        print(f"\nAdvanced Weather Assistant: {response_message['content']}\n")
                break
        else:
            print(
                "\nAdvanced Weather Assistant: I stopped after reaching the"
                " maximum number of tool iterations.\n"
            )

    return messages


# =========================
# Bonus evaluation system
# =========================

def _single_turn_basic(query: str) -> Tuple[str, float, List[Dict[str, Any]]]:
    messages = [{"role": "system", "content": basic_system_message}, {"role": "user", "content": query}]
    start = time.perf_counter()
    final_messages = process_messages(client, deepcopy(messages), weather_tools, available_functions)
    elapsed = time.perf_counter() - start
    assistant_messages = [m for m in final_messages if m.get("role") == "assistant" and m.get("content")]
    final_text = assistant_messages[-1]["content"] if assistant_messages else "No response generated."
    return final_text, elapsed, final_messages


def _single_turn_cot(query: str) -> Tuple[str, float, List[Dict[str, Any]]]:
    messages = [{"role": "system", "content": cot_system_message}, {"role": "user", "content": query}]
    start = time.perf_counter()
    final_messages = process_messages(client, deepcopy(messages), cot_tools, available_functions)
    elapsed = time.perf_counter() - start
    assistant_messages = [m for m in final_messages if m.get("role") == "assistant" and m.get("content")]
    final_text = assistant_messages[-1]["content"] if assistant_messages else "No response generated."
    return final_text, elapsed, final_messages


def _single_turn_advanced(query: str, max_iterations: int = 5) -> Tuple[str, float, List[Dict[str, Any]]]:
    messages = [{"role": "system", "content": advanced_system_message}, {"role": "user", "content": query}]
    start = time.perf_counter()

    final_text = "No response generated."
    for _ in range(max_iterations):
        messages, response_message = process_messages_advanced(client, messages, advanced_tools, available_functions)
        if not extract_tool_calls(response_message):
            final_text = response_message.get("content") or final_text
            break

    elapsed = time.perf_counter() - start
    return final_text, elapsed, messages


def request_tool_calls_for_query(query: str) -> List[Dict[str, Any]]:
    probe_messages = [
        {"role": "system", "content": advanced_system_message},
        {"role": "user", "content": query},
    ]
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=probe_messages,
        tools=advanced_tools,
    )
    message = normalize_message(response.choices[0].message)
    return extract_tool_calls(message)


def save_evaluation_to_csv(filename: str, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "agent_type",
        "query",
        "response",
        "response_time_seconds",
        "user_rating",
        "sequential_time_seconds",
        "parallel_time_seconds",
        "speedup",
    ]
    file_exists = os.path.exists(filename)

    with open(filename, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def run_bonus_evaluation() -> None:
    print("\nBonus Evaluation Mode")
    query = input("Enter one weather query to evaluate with all three agents: ").strip()

    basic_response, basic_time, _ = _single_turn_basic(query)
    cot_response, cot_time, _ = _single_turn_cot(query)
    advanced_response, advanced_time, _ = _single_turn_advanced(query)

    timing_info = {"sequential_time": None, "parallel_time": None, "speedup": None}
    try:
        tool_calls = request_tool_calls_for_query(query)
        if len(tool_calls) > 1:
            comparison = compare_parallel_vs_sequential(tool_calls, available_functions)
            timing_info = {
                "sequential_time": comparison["sequential_time"],
                "parallel_time": comparison["parallel_time"],
                "speedup": comparison["speedup"],
            }
    except Exception as exc:
        print(f"Could not compute sequential vs parallel timing: {exc}")

    print("\n===== SIDE-BY-SIDE RESULTS =====")
    print(f"\n[Basic Agent | {basic_time:.4f}s]\n{basic_response}")
    print(f"\n[Chain of Thought Agent | {cot_time:.4f}s]\n{cot_response}")
    print(f"\n[Advanced Agent | {advanced_time:.4f}s]\n{advanced_response}")

    if timing_info["sequential_time"] is not None:
        print("\n===== TOOL EXECUTION TIMING =====")
        print(f"Sequential execution: {timing_info['sequential_time']:.4f}s")
        print(f"Parallel execution:   {timing_info['parallel_time']:.4f}s")
        print(f"Observed speedup:     {timing_info['speedup']:.2f}x")
    else:
        print("\nNo multi-tool parallel timing was generated for this query.")

    rows = []
    for agent_type, response_text, response_time in [
        ("Basic", basic_response, basic_time),
        ("ChainOfThought", cot_response, cot_time),
        ("Advanced", advanced_response, advanced_time),
    ]:
        rating_raw = input(f"Rate the {agent_type} response from 1 to 5: ").strip()
        try:
            rating = int(rating_raw)
            if rating < 1 or rating > 5:
                raise ValueError
        except ValueError:
            print("Invalid rating entered. Saving blank rating instead.")
            rating = ""

        rows.append(
            {
                "agent_type": agent_type,
                "query": query,
                "response": response_text,
                "response_time_seconds": f"{response_time:.6f}",
                "user_rating": rating,
                "sequential_time_seconds": (
                    f"{timing_info['sequential_time']:.6f}" if timing_info["sequential_time"] is not None else ""
                ),
                "parallel_time_seconds": (
                    f"{timing_info['parallel_time']:.6f}" if timing_info["parallel_time"] is not None else ""
                ),
                "speedup": f"{timing_info['speedup']:.6f}" if timing_info["speedup"] is not None else "",
            }
        )

    output_csv = "agent_evaluation_results.csv"
    save_evaluation_to_csv(output_csv, rows)
    print(f"\nSaved evaluation results to {output_csv}\n")


# =========================
# Main entry point
# =========================

def main() -> None:
    ensure_env_ready()

    choice = input(
        "Choose an agent type (1: Basic, 2: Chain of Thought, 3: Advanced, 4: Bonus Evaluation): "
    ).strip()

    if choice == "1":
        run_conversation(client, basic_system_message)
    elif choice == "2":
        run_conversation(client, cot_system_message)
    elif choice == "3":
        run_conversation_advanced(client, advanced_system_message)
    elif choice == "4":
        run_bonus_evaluation()
    else:
        print("Invalid choice. Defaulting to Basic agent.")
        run_conversation(client, basic_system_message)


if __name__ == "__main__":
    main()