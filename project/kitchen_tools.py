import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

NOW = "12:00"
TIME = r"^([01]\d|2[0-3]):[0-5]\d$"


# == Tools
@tool
def read_orders() -> str:
    """List the pending orders: meal, quantity, arrival time, station and cooking minutes."""
    orders = get_orders()
    if not orders:
        return "There are no pending orders."
    lines = [f"Order {o['id']}: {o['quantity']} x {o['meal']}, arrived {o['arrived']}, "
             f"needs the {o['station']} for {o['minutes']} minutes" for o in orders]
    return f"The time now is {NOW}.\n" + "\n".join(lines)


@tool
def check_stock(order_id: int) -> str:
    """Compare the ingredients one order needs with what is left after the older orders."""
    enough, lines = compare_stock(order_id)
    result = "ENOUGH ingredients" if enough else "NOT ENOUGH ingredients"
    return f"Order {order_id}: {result}\n" + "\n".join(lines)


@tool
def check_equipment() -> str:
    """Show which stations are free and when the busy ones will be free."""
    stations = get_stations()
    if not stations:
        return "No equipment data was found."
    lines = [f"{name}: " + ("free now" if free_from == NOW else f"busy until {free_from}")
             for name, free_from in stations.items()]
    return "Each station cooks one portion at a time.\n" + "\n".join(lines)


class PlanRow(BaseModel):
    """One line of the plan."""
    order_id: int
    start: str = Field(pattern=TIME, description="Start time as HH:MM")
    ready: str = Field(pattern=TIME, description="Ready time as HH:MM")


@tool
def check_plan(rows: list[PlanRow]) -> str:
    """Check the times of a plan before showing it to the manager.
    Put in only the orders that can be cooked. PLAN OK comes with the lines to show."""
    orders = {order["id"]: order for order in get_orders()}
    free_from = get_stations()
    waiting = set(orders)
    problems = []
    lines = []

    for row in sorted(rows, key=lambda r: r.start):
        name = f"Order {row.order_id}"
        if row.order_id not in waiting:
            problems.append(f"{name} does not exist or is in the plan twice.")
            continue
        waiting.remove(row.order_id)

        order = orders[row.order_id]
        station = order["station"]
        if station not in free_from:
            problems.append(f"{name}: there is no data about the {station}.")
            continue

        ready = add_minutes(row.start, order["minutes"])
        if not compare_stock(row.order_id)[0]:
            problems.append(f"{name}: not enough ingredients.")
        if row.start < free_from[station]:
            problems.append(f"{name}: the {station} is only free from {free_from[station]}.")
        if row.ready != ready:
            problems.append(f"{name}: if it starts at {row.start} it is ready at {ready}, not {row.ready}.")
        free_from[station] = max(free_from[station], ready)
        lines.append(f"{name}: {order['quantity']} x {order['meal']}, {station}, {row.start} to {ready}")

    if not rows:
        problems.append("The plan is empty.")

    if problems:
        result = "PLAN HAS PROBLEMS\n" + "\n".join(problems)
    else:
        result = "PLAN OK\n" + "\n".join(sorted(lines))
    if waiting:
        result += f"\nNot in the plan: orders {sorted(waiting)}. Tell the manager why."
    return result


@tool
def change_order(order_id: int, new_meal: str) -> str:
    """Change the meal of one order. It runs only after the manager typed yes."""
    new_meal = new_meal.strip().capitalize()
    if new_meal not in get_menu():
        raise ValueError(f"'{new_meal}' is not on the menu. The menu is: {get_menu()}")
    if order_id not in [order["id"] for order in get_orders()]:
        raise ValueError(f"Order {order_id} does not exist.")
    query("UPDATE orders SET meal = ? WHERE id = ?", (new_meal, order_id))
    return f"Order {order_id} is now {new_meal}."


@tool
def add_order(meal: str, quantity: int) -> str:
    """Add a new order. It runs only after the manager typed yes.
    Returns the order number and its status."""
    meal = meal.strip().capitalize()
    if meal not in get_menu():
        raise ValueError(f"'{meal}' is not on the menu. The menu is: {get_menu()}")
    if quantity < 1:
        raise ValueError("The quantity must be 1 or more.")
    new_id = max([order["id"] for order in get_orders()], default=0) + 1
    query("INSERT INTO orders (id, meal, quantity, arrived) VALUES (?, ?, ?, ?)", (new_id, meal, quantity, NOW))
    enough, lines = compare_stock(new_id)
    status = "It can be cooked." if enough else "PENDING: not enough ingredients."
    return f"Order {new_id} was added: {quantity} x {meal}. {status}\n" + "\n".join(lines)


@tool
def show_menu() -> str:
    """List all the meals on the menu."""
    return "The menu is: " + ", ".join(get_menu())


# == Helpers
def add_minutes(clock, minutes):
    total = int(clock[:2]) * 60 + int(clock[3:]) + minutes
    return f"{total // 60:02}:{total % 60:02}"


def compare_stock(order_id):
    left = get_stock()

    for order in get_orders():
        needs = {name: grams * order["quantity"] for name, grams in get_recipe(order["meal"]).items()}
        enough = all(left.get(name, 0) >= grams for name, grams in needs.items())

        if order["id"] == order_id:
            lines = [f"- {name}: needs {grams} g, {left.get(name, 0)} g left"
                     for name, grams in needs.items()]
            return enough, lines

        if enough:
            for name, grams in needs.items():
                left[name] -= grams

    raise ValueError(f"Order {order_id} does not exist.")


# == Data
DB_FILE = Path(__file__).parent / "kitchen.db"

SCENARIOS = {
    "1": "Full stock",
    "2": "Cheese for one pizza only",
    "3": "Oven busy until 12:20",
    "4": "Equipment data is missing",
}

START_DATA = """
DROP TABLE IF EXISTS meals;    CREATE TABLE meals (name, station, minutes);
DROP TABLE IF EXISTS recipes;  CREATE TABLE recipes (meal, ingredient, grams);
DROP TABLE IF EXISTS orders;   CREATE TABLE orders (id, meal, quantity, arrived);
DROP TABLE IF EXISTS stock;    CREATE TABLE stock (ingredient, grams);
DROP TABLE IF EXISTS stations; CREATE TABLE stations (name, free_from);

INSERT INTO meals VALUES ('Cheese pizza', 'oven', 15), ('Tomato pizza', 'oven', 12),
    ('Fries', 'fryer', 5), ('Chicken burger', 'grill', 10);
INSERT INTO recipes VALUES
    ('Cheese pizza', 'dough', 250), ('Cheese pizza', 'tomato sauce', 80), ('Cheese pizza', 'cheese', 150),
    ('Tomato pizza', 'dough', 250), ('Tomato pizza', 'tomato sauce', 120), ('Tomato pizza', 'olives', 30),
    ('Fries', 'potatoes', 200),
    ('Chicken burger', 'bun', 80), ('Chicken burger', 'chicken', 150), ('Chicken burger', 'lettuce', 20);
INSERT INTO orders VALUES (1, 'Cheese pizza', 1, '11:55'), (2, 'Cheese pizza', 1, '11:57'), (3, 'Fries', 1, '11:58');
INSERT INTO stock VALUES ('dough', 1000), ('tomato sauce', 500), ('cheese', 1000), ('olives', 100),
    ('potatoes', 2000), ('bun', 400), ('chicken', 900), ('lettuce', 200);
INSERT INTO stations VALUES ('oven', '12:00'), ('fryer', '12:00'), ('grill', '12:00');
"""


def query(sql, values=()):
    with closing(sqlite3.connect(DB_FILE)) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute(sql, values)]
        db.commit()
        return rows


def reset_database(scenario="1"):
    with closing(sqlite3.connect(DB_FILE)) as db:
        db.executescript(START_DATA)
    if scenario == "2":
        query("UPDATE stock SET grams = 200 WHERE ingredient = 'cheese'")
    if scenario == "3":
        query("UPDATE stations SET free_from = '12:20' WHERE name = 'oven'")
    if scenario == "4":
        query("DELETE FROM stations")


def get_orders():
    return query("""SELECT id, meal, quantity, arrived, station, minutes * quantity AS minutes
                    FROM orders JOIN meals ON meals.name = orders.meal ORDER BY id""")


def get_menu():
    return [row["name"] for row in query("SELECT name FROM meals")]


def get_stock():
    return {row["ingredient"]: row["grams"] for row in query("SELECT * FROM stock")}


def get_recipe(meal):
    return {row["ingredient"]: row["grams"] for row in query("SELECT * FROM recipes WHERE meal = ?", (meal,))}


def get_stations():
    return {row["name"]: row["free_from"] for row in query("SELECT * FROM stations")}
