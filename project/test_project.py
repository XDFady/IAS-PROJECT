from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

import rag
from agent import MAX_STEPS, build_agent
from kitchen_tools import (add_order, change_order, check_equipment, check_plan, check_stock, get_menu,
                           get_orders, get_recipe, read_orders, reset_database, show_menu)


# == Helpers
class FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def use_tool(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def plan(*rows):
    return check_plan.invoke({"rows": [{"order_id": i, "start": start, "ready": ready} for i, start, ready in rows]})


def run_agent(answers, tools, manager_says=True):
    agent = build_agent(FakeLLM(responses=answers), tools, lambda call: manager_says)
    return agent.invoke({"messages": [HumanMessage("Hello")], "steps": 0})


# == Scenarios
def test_full_stock():
    reset_database("1")
    assert "Order 3: 1 x Fries" in read_orders.invoke({})
    assert "PLAN OK" in plan((1, "12:00", "12:15"), (2, "12:15", "12:30"), (3, "12:00", "12:05"))
    assert "Order 1: 1 x Cheese pizza, oven, 12:00 to 12:15" in plan((1, "12:00", "12:15"))


def test_wrong_plans_are_found():
    reset_database("1")
    assert "only free from 12:15" in plan((1, "12:00", "12:15"), (2, "12:05", "12:20"))
    assert "ready at 12:15, not 12:10" in plan((1, "12:00", "12:10"))
    assert "does not exist" in plan((99, "12:00", "12:10"))
    assert "The plan is empty" in plan()


def test_less_cheese():
    reset_database("2")
    assert "Order 1: ENOUGH" in check_stock.invoke({"order_id": 1})
    assert "Order 2: NOT ENOUGH" in check_stock.invoke({"order_id": 2})
    assert "Order 3: ENOUGH" in check_stock.invoke({"order_id": 3})
    change_order.invoke({"order_id": 2, "new_meal": "Tomato pizza"})
    assert "Order 2: ENOUGH" in check_stock.invoke({"order_id": 2})
    assert "PLAN OK" in plan((1, "12:00", "12:15"), (2, "12:15", "12:27"), (3, "12:00", "12:05"))


def test_busy_oven():
    reset_database("3")
    assert "oven: busy until 12:20" in check_equipment.invoke({})
    assert "only free from 12:20" in plan((1, "12:00", "12:15"))
    assert "PLAN OK" in plan((1, "12:20", "12:35"), (2, "12:35", "12:50"), (3, "12:00", "12:05"))


def test_no_equipment_data():
    reset_database("4")
    assert "No equipment data" in check_equipment.invoke({})
    assert "no data about the oven" in plan((1, "12:00", "12:15"))


# == RAG
QUESTIONS = {
    "What can we offer if there is no cheese?": ["rule_substitutions.md"],
    "Why does the second pizza wait for the oven?": ["rule_order_priority.md"],
    "Who must approve a change to an order?": ["rule_manager_approval.md"],
    "Does the tomato pizza contain milk?": ["rule_allergies.md", "recipe_tomato_pizza.md"],
    "How long can a guest wait?": ["rule_waiting_time.md"],
    "How hot must the chicken be?": ["recipe_chicken_burger.md"],
    "How do I cook fries?": ["recipe_fries.md"],
    "Can the oven cook two pizzas together?": ["rule_equipment.md"],
    "The oven is broken, what do we do?": ["rule_equipment.md"],
    "What do we do if there are no potatoes?": ["rule_substitutions.md"],
    "How much dough is in a cheese pizza?": ["recipe_cheese_pizza.md"],
    "substitution rules for missing ingredient": ["rule_substitutions.md"],
    "Which order goes first?": ["rule_order_priority.md"],
    "Can I put a burger in the oven?": ["rule_equipment.md"],
    "Do fries contain wheat?": ["rule_allergies.md"],
    "Can the agent change the stock alone?": ["rule_manager_approval.md"],
    "How long does a tomato pizza cook?": ["recipe_tomato_pizza.md"],
    "What if the guest waits more than 40 minutes?": ["rule_waiting_time.md"],
    "Can I replace chicken with other meat?": ["rule_substitutions.md"],
    "What if an order takes too long?": ["rule_waiting_time.md"],
}


def test_rag_finds_the_right_document():
    search = rag.make_search_tool(rag.build_store())
    found = 0
    for question, sources in QUESTIONS.items():
        text = search.invoke({"question": question})
        if any(source in text for source in sources):
            found += 1
        else:
            print("   not found:", question)
    print(f"   {found} of {len(QUESTIONS)} questions found the right document")
    assert found == len(QUESTIONS)
    assert "No document" in search.invoke({"question": "How do I fix a car engine?"})


def test_documents_match_the_kitchen_data():
    reset_database("1")
    documents = {doc.metadata["source"]: doc.page_content for doc in rag.load_documents()}
    assert len(documents) >= 10
    for meal in get_menu():
        text = documents["recipe_" + meal.lower().replace(" ", "_") + ".md"]
        for ingredient, grams in get_recipe(meal).items():
            assert f"{grams} g {ingredient}" in text


# == Agent
def test_manager_approval():
    for manager_says, meal in [(False, "Cheese pizza"), (True, "Tomato pizza")]:
        reset_database("2")
        answers = [use_tool("change_order", order_id=2, new_meal="Tomato pizza"), AIMessage("Done")]
        run_agent(answers, [change_order], manager_says)
        assert get_orders()[1]["meal"] == meal


def test_add_order():
    assert "Tomato pizza" in show_menu.invoke({})
    for manager_says, count in [(False, 3), (True, 4)]:
        reset_database("2")
        run_agent([use_tool("add_order", meal="Fries", quantity=1), AIMessage("Done")], [add_order], manager_says)
        assert len(get_orders()) == count
    assert "PENDING" in add_order.invoke({"meal": "Cheese pizza", "quantity": 1})
    assert "not enough ingredients" in plan((5, "12:00", "12:15"))


def test_tool_error_does_not_stop_the_agent():
    @tool
    def broken_tool() -> str:
        """A tool that always fails."""
        raise RuntimeError("the database is closed")

    result = run_agent([use_tool("broken_tool"), use_tool("wrong_name"), AIMessage("I could not check")],
                       [broken_tool])
    assert result["messages"][2].content == "TOOL ERROR: the database is closed"
    assert "TOOL ERROR" in result["messages"][4].content
    assert result["messages"][-1].content == "I could not check"


def test_step_limit():
    @tool
    def again() -> str:
        """Do it again."""
        return "ok"

    result = run_agent([use_tool("again")], [again])
    assert result["steps"] == MAX_STEPS
    assert not result["messages"][-1].tool_calls


def test_model_error():
    class BrokenLLM(FakeLLM):
        def _generate(self, *args, **kwargs):
            raise RuntimeError("no internet")

    agent = build_agent(BrokenLLM(responses=[]), [], lambda call: True)
    result = agent.invoke({"messages": [HumanMessage("Hello")], "steps": 0})
    assert "language model failed" in result["messages"][-1].content


if __name__ == "__main__":
    tests = [(name, test) for name, test in list(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, test in tests:
        try:
            test()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, "->", repr(error))
    print(f"\n{len(tests) - failed} of {len(tests)} tests passed")
