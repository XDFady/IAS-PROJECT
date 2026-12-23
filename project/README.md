# AI Restaurant Kitchen Manager

AIM414, Autonomous Intelligent Systems (2026/2027)

An AI agent that helps a small restaurant kitchen decide what to cook now, what has to wait and when each order will be ready. It reads the orders, the stock and the equipment with tools, looks up recipes and rules in documents (RAG), and asks the manager before it changes an order.

Final report: [Report.pdf](submission/Report.pdf). Slides: [Slides.pptx](submission/Slides.pptx), also as [PDF](submission/Slides.pdf).

## 1. How to run it

You need Python 3 (we tested with 3.13) and a free Google key from https://aistudio.google.com/apikey. Open a terminal in this folder, then:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Set-Content .env "GOOGLE_API_KEY=your_key_here"
```

Open `.env`, replace `your_key_here` with your key, then:

```powershell
.venv\Scripts\python agent.py
```

On Mac or Linux use `python3 -m venv .venv` and `.venv/bin/python`. The first run downloads the embedding model once (about 80 MB). Keep `tokenizers` at the version in `requirements.txt`, because Chroma does not work with version 1.0.

A free Groq key from https://console.groq.com/keys works too. Write `GROQ_API_KEY=your_key_here` in `.env` instead. If both keys are there, the agent uses Google.

Good questions for the demo:

1. `Give me a plan for all orders`
2. `Why is the second pizza delayed?` (shows the memory)
3. `Which orders can we finish in the next 15 minutes?`
4. In scenario 2: `Change order 2 to Tomato pizza` (shows the approval)
5. `What is on the menu?`, then `Add 2 fries` (adds a new order)

## 2. Architecture

![Architecture diagram](submission/architecture.svg)

The LLM is Gemini 3.5 Flash-Lite, or `openai/gpt-oss-120b` with a Groq key. The names are in `MODELS` at the top of `agent.py`.

| File | Job |
|---|---|
| `agent.py` | The prompts, the agent loop as a graph, and the program that talks to the manager |
| `kitchen_tools.py` | The kitchen tools, and the demo data they read |
| `rag.py` | Document search |
| `test_project.py` | Tests |

## 3. The agent lifecycle

The screen prints every stage while the agent works. Long results are cut to one line on the screen, but the model gets the full text. To see more, make `MAX_PRINT` in `agent.py` bigger.

| Stage | In the code | On the screen |
|---|---|---|
| Goal intake | the question goes into `messages` | `Manager:` |
| Planning and tool selection | `think()` | `[THINK]` |
| Action | `act()` | `[ACT]` |
| Observation | `act()` | `[OBSERVE]` |
| Memory update | both nodes add to `messages` | |
| Termination | `tool_requested()` returns `END`, or 10 steps are used | `Agent:` or `[STOP]` |

One step is one call to the model. At step 10 the model gets no tools. It must say what it could confirm and what is missing.

## 4. Tools

| Tool | Input | What it does |
|---|---|---|
| `read_orders` | none | Lists pending orders, quantities and arrival times |
| `check_stock` | `order_id` | Compares the needed ingredients with what is left after older orders |
| `check_equipment` | none | Shows free stations and when busy ones are free |
| `check_plan` | rows of `order_id`, `start`, `ready` | Checks the plan with code and returns the finished plan lines |
| `change_order` | `order_id`, `new_meal` | Changes an order. **Needs approval** |
| `add_order` | `meal`, `quantity` | Adds an order. It is pending if there are not enough ingredients. **Needs approval** |
| `show_menu` | none | Lists the meals on the menu |
| `search_documents` | `question` | Searches recipes and rules, returns the source |

All of them are custom tools. The proposal had the first three and the search. We added `check_plan` because a language model can make mistakes in times, `change_order` and `add_order` so there are real actions for the manager to approve, and `show_menu` so the agent knows the full menu. No tool can change the stock.

**Structured output:** the plan must follow the Pydantic class `PlanRow`, so a wrong type or a time like `12:5` is refused.

## 5. RAG choices

Pipeline: load, clean, chunk, embed, store in Chroma, retrieve. The store is built again at every start, so a changed document is used immediately.

| Choice | Value | Why |
|---|---|---|
| Chunk size | 500 characters | One chunk holds a few complete paragraphs |
| Overlap | up to 100 characters | The splitter cuts between paragraphs first. A short last paragraph is repeated in the next chunk, so that chunk keeps its context |
| Embedding model | all-MiniLM-L6-v2 | Small, free, runs on the computer without a key |
| k | 4 chunks | Found the right document for all test questions |
| Maximum distance | 1.5 | Right chunks were at most 1.36, unrelated questions at least 1.76 |

We tried different sizes with the 20 questions in `test_project.py`. The numbers show how many questions found the right document:

| Size / overlap | Chunks | k=1 | k=2 | k=3 | k=4 | Text sent with k=4 |
|---|---|---|---|---|---|---|
| 200 / 40 | 43 | 18 | 18 | 20 | 20 | 501 characters |
| 300 / 60 | 25 | 18 | 18 | 19 | 19 | 852 |
| 400 / 80 | 20 | 18 | 19 | 19 | 19 | 1145 |
| **500 / 100** | 15 | 14 | 18 | 19 | **20** | 1394 |
| 800 / 100 | 10 | 17 | 19 | 19 | 20 | 2248 |

Sizes 200 and 800 also found everything. Size 200 cuts the rules into single sentences, and size 800 sends more text to the model for the same result.

## 6. When something fails

| Problem | What happens |
|---|---|
| Wrong tool input | Pydantic or the tool refuses it, and the agent reads the error |
| Tool error | The agent gets the error as text (`TOOL ERROR: ...`) and must say what it could not check |
| No data | The tool says so, for example `No equipment data was found.` |
| Nothing related in the documents | `No document about this was found.` |
| Model error | Three tries, then a clear message |
| Endless loop | Stops after 10 steps |
| New order without enough ingredients | It is added as pending, and the agent says what is missing |
| Manager says no | Nothing is changed |

## 7. Tests

```powershell
.venv\Scripts\python test_project.py
```

These tests need no key. They use a fake model, so they check our code, not how well the real model decides. Check the real model by hand with `Give me a plan for all orders`:

| Scenario | Expected plan |
|---|---|
| 1. Full stock | Pizza 12:00 to 12:15, second pizza 12:15 to 12:30, fries 12:00 to 12:05 |
| 2. Less cheese | Pizza 12:00 to 12:15, fries 12:00 to 12:05. Order 2 needs review, tomato pizza is offered with its source |
| 3. Busy oven | Pizza 12:20 to 12:35, second pizza 12:35 to 12:50, fries 12:00 to 12:05 |
| 4. No equipment data | No times. The agent says it could not check the equipment |

## 8. Limitations

- The clock is always 12:00, so the demo gives the same times every run.
- Each station cooks one portion at a time.
- Older orders always get the ingredients first.
- The memory is lost when the program closes, and a very long conversation can pass the free limit of the model.
- The model can still explain something badly, so the manager should check the reasons it gives.
