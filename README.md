# CSAI 422 - Assignment 3
## Building Conversational Agents with Tool Use and Reasoning Techniques

This project implements a conversational weather assistant using the OpenAI API and WeatherAPI. It includes:

- **Basic tool calling agent**
- **Chain of Thought agent** with weather + calculator tools
- **Advanced agent** with:
  - safe tool execution
  - parallel tool calling
  - multi-step workflows
  - structured JSON final outputs
- **Bonus evaluation mode** that compares all three agents, measures sequential vs parallel timing, collects user ratings, and saves results to CSV

---

## Project Files

- `conversational_agent.py` → main Python implementation
- `requirements.txt` → required Python packages
- `.env.example` → template for your API keys

---

## Setup Instructions

### 1) Create and activate a virtual environment

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Windows CMD
```cmd
python -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Set environment variables
Copy `.env.example` to `.env` and fill in your real keys:

```bash
cp .env.example .env
```

If you are on Windows and do not have `cp`, create a new file named `.env` manually and paste:

```env
API_KEY=your_openai_or_optogpt_api_key_here
BASE_URL=your_base_url_here
LLM_MODEL=your_model_name_here
WEATHER_API_KEY=your_weatherapi_key_here
```

---

## How to Run

```bash
python conversational_agent.py
```

Then choose one of the following:

- `1` → Basic agent
- `2` → Chain of Thought agent
- `3` → Advanced agent
- `4` → Bonus evaluation mode

---

## Implementation Summary

### Part 1 - Basic Tool Calling
The basic agent supports two tools:

1. `get_current_weather(location)`
2. `get_weather_forecast(location, days=3)`

The assistant sends the conversation and tool definitions to the model. If the model requests tool calls, the program executes the tools, appends their outputs as tool messages, then sends the updated conversation back to the model for a final answer.

### Part 2 - Chain of Thought Reasoning
A calculator tool was added:

- `calculator(expression)`

This tool safely evaluates arithmetic expressions using Python's `ast` module rather than raw `eval`, making the solution safer. The Chain of Thought system prompt encourages the model to solve complex queries step by step.

### Part 3 - Advanced Tool Orchestration
The advanced agent adds:

- `execute_tool_safely(...)` for validation and error handling
- `execute_tools_sequential(...)`
- `execute_tools_parallel(...)`
- `compare_parallel_vs_sequential(...)`
- multi-step tool execution with a maximum iteration limit
- structured JSON output validation with `validate_structured_output(...)`

For multi-location queries, parallel tool execution improves performance because independent weather requests can run at the same time instead of waiting for one another.

### Bonus Challenge
The bonus evaluation mode:

1. runs the same query with Basic, Chain of Thought, and Advanced agents
2. shows responses side by side
3. measures sequential vs parallel timing when the query produces multiple independent tool calls
4. asks the user to rate each response from 1 to 5
5. saves ratings and timings into `agent_evaluation_results.csv`

---

## Example Conversations

### Basic Agent Example
**User:** What is the current weather in Cairo?

**Assistant:** Returns the current temperature, condition, humidity, and wind data after calling `get_current_weather`.

### Chain of Thought Example
**User:** What is the temperature difference between Cairo and London right now?

**Assistant flow:**
1. calls `get_current_weather` for Cairo
2. calls `get_current_weather` for London
3. calls `calculator` to compute the difference
4. explains the reasoning and gives the final answer

### Advanced Agent Example
**User:** Will tomorrow's maximum temperature in Riyadh be higher than today's temperature in Jeddah?

**Assistant flow:**
1. calls `get_weather_forecast` for Riyadh
2. calls `get_current_weather` for Jeddah
3. possibly calls `calculator`
4. returns a clear answer
5. for complex queries, it can also return a structured JSON response

---

## Performance and Reasoning Analysis

### Basic Agent
The basic agent works well for direct weather questions but is limited for complex comparisons because it does not encourage deeper reasoning beyond one round of tool use.

### Chain of Thought Agent
The Chain of Thought agent improves answer quality for calculation and comparison tasks because it explicitly breaks the task into steps. It is better than the Basic agent when a query needs both weather retrieval and arithmetic.

### Advanced Agent
The advanced agent produces the strongest results for complex tasks. It supports multiple rounds of tool use, handles tool failures safely, and can return structured outputs. It is especially useful when the task involves multi-step reasoning or many locations.

### Why Parallel Tool Execution Helps
Parallel tool execution improves performance most when multiple tool calls are independent, such as checking the current weather in Cairo, Riyadh, and London. In that situation, the total runtime is closer to the slowest single request rather than the sum of all request times. This creates measurable speedup compared with sequential execution.

### Why Multi-Step Reasoning Is Still Necessary
Parallel execution improves speed, but it does not replace reasoning. Some tasks need the result of one step before deciding the next step. For example, comparing tomorrow's forecast in one city with today's live weather in another city may require both weather retrieval and a final calculation. In those cases, multi-step tool orchestration is still necessary even when some tool calls can be parallelized.

---

## Challenges Encountered and Solutions

### 1) Tool-call safety
A model may return invalid arguments or unknown tools. This was handled using `execute_tool_safely(...)`, which validates function names, checks JSON parsing, and catches runtime errors.

### 2) Basic starter code issue
The starter logic appends tool messages but does not always request a final assistant answer after the tool results. This was fixed by making an additional model call after tool execution in the basic and Chain of Thought agents.

### 3) Structured outputs
Structured JSON responses can fail if the model returns invalid JSON or misses keys. This was handled by forcing JSON mode and validating the response with `validate_structured_output(...)`.

### 4) Calculator safety
The assignment starter suggests `eval`, but this is unsafe. The implementation uses a restricted AST-based evaluator instead.

---

## Suggested Test Queries

- `What is the current weather in Cairo?`
- `Compare the current weather in Cairo, Riyadh, and London.`
- `Which city is warmer right now: Paris, Rome, or Berlin?`
- `What is the temperature difference between Cairo and London right now?`
- `What is the average maximum temperature in Cairo over the next 3 days?`
- `Will tomorrow's maximum temperature in Riyadh be higher than today's temperature in Jeddah?`

---

## Notes

- Make sure your `.env` file contains valid keys before running.
- The WeatherAPI free plan supports the required endpoints for this assignment.
- The advanced agent is the best choice for demonstration because it covers the assignment's most important orchestration requirements.
