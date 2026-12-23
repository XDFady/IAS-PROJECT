import os
from pathlib import Path
from textwrap import shorten
from typing import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, START, StateGraph

from kitchen_tools import (SCENARIOS, add_order, change_order, check_equipment, check_plan, check_stock,
                           read_orders, reset_database, show_menu)
from rag import build_store, make_search_tool

MODELS = {
    "GOOGLE_API_KEY": "google_genai:gemini-3.5-flash-lite",
    "GROQ_API_KEY": "groq:openai/gpt-oss-120b",
}
MAX_STEPS = 10
MAX_PRINT = 90
NEEDS_APPROVAL = ["change_order", "add_order"]


# == Prompts
SYSTEM_PROMPT = """
You are the kitchen manager's assistant in a small restaurant.

TASK
- Decide which orders to start now, which must wait, and when each one is ready.
- Choose the tools yourself. Use each result to decide what to check next.
- Before you give a plan, check the orders, the stock of every order and the equipment.
  Then send the plan to check_plan. If it has problems, fix the plan and check it again.

RULES
- Use only facts from the tools. Never guess a time, an amount or a rule.
- The kitchen can change, so check it again for every new plan.
- If a tool fails or returns no data, say what you could not check.
- Give a time only for an order that check_plan accepted with PLAN OK. If check_plan cannot
  accept any order, give no times at all and say what you could not check.
- If an ingredient is missing, mark the order as "needs review", search the documents for the
  substitution rules and explain the options. The other orders can still go ahead.
  Say what is missing and ask "What do you want to do?". Never say it is waiting for approval.
- Call add_order or change_order only when the manager asks for it. Then call it at once, with
  no other tool before or after it, and do not make a plan. The program itself asks the manager
  to approve before the tool runs, so never say that approval is needed or was requested. If
  the manager refuses, do not try again.
- After add_order, answer in one or two sentences: the order number, and if it can be cooked.
  If it is PENDING, say what is missing and ask "What do you want to do?".
- When you use a document, write its source like this: [rule_substitutions.md, part 1].
- If the question is not about this kitchen, say that you only help with the kitchen.

ANSWER
- Use short, clear sentences.
- Write plain text for a terminal. Never use tables, "|", "**" or "#".
- Show a plan by copying the order lines from the PLAN OK result of check_plan. Do not change
  them. They look like this: Order 1: 1 x Cheese pizza, oven, 12:00 to 12:15
- After the plan, say why any order is late or waiting.

EXAMPLE
Question: "What is ready first?"
Tools: read_orders, check_stock for every order, check_equipment, check_plan
Answer: "The fries are ready first, at 12:05. The fryer is free and there are enough potatoes."
"""

LIMIT_PROMPT = """
You are the kitchen manager's assistant. You reached the step limit, so you cannot check
anything else. Use only the notes below. Say what you could confirm and what is still missing.

QUESTION: {question}

NOTES FROM THE TOOLS:
{notes}
"""


# == Agent
class AgentState(TypedDict):
    messages: list
    steps: int


def build_agent(llm, tools, ask_manager):
    tools_by_name = {tool.name: tool for tool in tools}

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), MessagesPlaceholder("messages")]
    )
    brain = prompt | llm.bind_tools(tools).with_retry(stop_after_attempt=3)
    last_answer = ChatPromptTemplate.from_template(LIMIT_PROMPT) | llm

    def think(state: AgentState):
        messages = state["messages"]
        steps = state["steps"] + 1
        try:
            if steps < MAX_STEPS:
                reply = brain.invoke({"messages": messages})
            else:
                print(f"[STOP]    limit of {MAX_STEPS} steps")
                question = [m.content for m in messages if isinstance(m, HumanMessage)][-1]
                notes = "\n".join(m.content for m in messages if isinstance(m, ToolMessage))
                answer = last_answer.invoke({"question": question, "notes": notes})
                reply = AIMessage(answer.text)
        except Exception as error:
            reply = AIMessage(f"Sorry, the language model failed, so I have no answer. ({error})")

        if not reply.text and not reply.tool_calls:
            reply = AIMessage("The model gave no answer. Check [OBSERVE], then ask again.")

        names = [call["name"] for call in reply.tool_calls]
        decision = "use " + ", ".join(names) if names else "I can answer now"
        print(f"[THINK]   step {steps}: {decision}")
        return {"messages": messages + [reply], "steps": steps}

    def act(state: AgentState):
        results = []
        for call in state["messages"][-1].tool_calls:
            print("[ACT]     " + shorten(f"{call['name']} {call['args']}", MAX_PRINT))
            try:
                if call["name"] in NEEDS_APPROVAL and not ask_manager(call):
                    text = "The manager refused. Nothing was changed."
                else:
                    text = tools_by_name[call["name"]].invoke(call["args"])
            except Exception as error:
                text = f"TOOL ERROR: {error}"
            print("[OBSERVE] " + shorten(text, MAX_PRINT))
            results.append(ToolMessage(content=text, tool_call_id=call["id"]))
        return {"messages": state["messages"] + results}

    def tool_requested(state: AgentState):
        return "act" if state["messages"][-1].tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("think", think)
    graph.add_node("act", act)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", tool_requested, ["act", END])
    graph.add_edge("act", "think")
    return graph.compile()


# == Program
def ask_manager(call):
    answer = input(f"[APPROVE?] {call['name']} {call['args']}  (yes/no): ")
    return answer.strip().lower() == "yes"


def main():
    load_dotenv(Path(__file__).parent / ".env")
    key = next((name for name in MODELS if os.getenv(name)), None)
    if not key:
        print("The key is missing. Create a file named .env with this line: GOOGLE_API_KEY=your_key")
        return

    print("Choose a scenario:")
    for number, name in SCENARIOS.items():
        print(f"  {number}. {name}")
    choice = input("Number (Enter = 1): ").strip()
    reset_database(choice if choice in SCENARIOS else "1")

    print("Reading the documents...")
    search_documents = make_search_tool(build_store())
    llm = init_chat_model(MODELS[key], max_retries=5)
    print("Model:", MODELS[key])

    tools = [read_orders, check_stock, check_equipment, check_plan,
             change_order, add_order, show_menu, search_documents]
    print("Tools:", ", ".join(tool.name for tool in tools))
    agent = build_agent(llm, tools, ask_manager)

    history = []
    while True:
        question = input("\nManager (or exit): ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        result = agent.invoke({"messages": history + [HumanMessage(question)], "steps": 0})
        history = result["messages"]
        print("\nAgent:", history[-1].text)


if __name__ == "__main__":
    main()
