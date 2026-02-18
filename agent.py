from langgraph.graph import StateGraph, END
from typing import TypedDict
from intent_classifier import plan_action
from tools import (
    check_balance,
    check_network,
    recharge_status,
    faq_search,
    escalate_ticket
)
import ollama
import json


# -----------------------
# Define State Schema
# -----------------------

class AgentState(TypedDict):
    input: str
    history: list
    plan: dict
    tool_result: dict
    response: str
    escalate: bool


# -----------------------
# Initialize Tools
# -----------------------

TOOLS = {
    "check_balance": check_balance,
    "check_network": check_network,
    "recharge_status": recharge_status,
    "faq_search": faq_search
}


# -----------------------
# Nodes
# -----------------------

def planner_node(state: AgentState):
    plan = plan_action(state["input"])
    state["plan"] = plan
    return state


def tool_node(state: AgentState):

    steps = state["plan"].get("steps", [])
    results = []

    for step in steps:
        tool_name = step.get("tool")
        arguments = step.get("arguments", {})

        if tool_name not in TOOLS:
            results.append({"tool": tool_name, "result": {"error": "Invalid tool"}})
            continue

        # Missing area_code handling
        if tool_name == "check_network" and not arguments.get("area_code"):
            results.append({
                "tool": "check_network",
                "result": {"status": "missing_info"}
            })
            continue

        tool_function = TOOLS[tool_name]
        result = tool_function(**arguments)

        results.append({
            "tool": tool_name,
            "result": result
        })

        state["history"].append({
            "role": "system",
            "content": f"{tool_name} result: {result}"
        })

    state["tool_result"] = results
    return state

def escalation_node(state: AgentState):

    ESCALATION_PROMPT = """
You are a telecom escalation engine.

Decide if escalation is needed.

Respond in JSON:
{
  "escalate": true or false
}
"""

    messages = [{"role": "system", "content": ESCALATION_PROMPT}]
    messages.extend(state["history"])

    try:
        response = ollama.chat(
            model="llama3",
            messages=messages,
            options={"temperature": 0}
        )

        decision = json.loads(response["message"]["content"])
        state["escalate"] = decision.get("escalate", False)

    except:
        state["escalate"] = False

    return state


def response_node(state: AgentState):

    if state["escalate"]:
        ticket = escalate_ticket("123", "LLM-based escalation")
        state["response"] = (
            f"⚠️ Issue Escalated!\n"
            f"Ticket ID: {ticket['ticket_id']}\n"
            f"{ticket['message']}"
        )
        return state

    responses = []

    for item in state["tool_result"]:
        tool_name = item["tool"]
        result = item["result"]

        if tool_name == "check_network":

             # If missing area_code
            if result.get("status") == "missing_info":
                responses.append("Please provide your area code.")
            else:
                responses.append(
                    f"Network status: {result['status']} "
                    f"(Reason: {result['reason']})"
                )

        elif tool_name == "check_balance":
            responses.append(
                f"Balance: {result['balance']} "
                f"(Validity: {result['validity']})"
            )

        elif tool_name == "recharge_status":
            responses.append(
                f"Recharge {result['status']} "
                f"(Amount: {result['amount']})"
            )

        else:
            responses.append(result.get("answer", ""))

    state["response"] = "\n".join(responses)
    return state


# -----------------------
# Build Graph
# -----------------------

def build_graph():

    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("tool", tool_node)
    workflow.add_node("escalation", escalation_node)
    workflow.add_node("response", response_node)

    workflow.set_entry_point("planner")

    workflow.add_edge("planner", "tool")
    workflow.add_edge("tool", "escalation")
    workflow.add_edge("escalation", "response")
    workflow.add_edge("response", END)

    return workflow.compile()


# -----------------------
# Public Agent Class
# -----------------------

class BharatAgent:

    def __init__(self):
        self.graph = build_graph()
        self.history = []

    def handle_query(self, user_input):

        state = {
            "input": user_input,
            "history": self.history + [{"role": "user", "content": user_input}],
            "plan": {},
            "tool_result": {},
            "response": "",
            "escalate": False
        }

        result = self.graph.invoke(state)

        self.history.append({"role": "assistant", "content": result["response"]})

        return result["response"]