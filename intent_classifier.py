import ollama
import json

SYSTEM_PROMPT = """
You are an AI planning agent for a telecom system.

Available tools:
1. check_balance(customer_id)
2. check_network(area_code)
3. recharge_status(customer_id)
4. faq_search(query)

If user asks multiple things, create multiple steps.

Respond ONLY in JSON format:

{
  "steps": [
    {
      "tool": "tool_name",
      "arguments": { ... }
    }
  ]
}

Rules:
- Use "123" for customer_id
- Extract area_code if present
- Always return valid JSON
- No explanation
"""


def plan_action(user_input):
    try:
        response = ollama.chat(
            model="llama3",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_input}
            ],
            options={"temperature": 0}
        )

        return json.loads(response["message"]["content"])

    except Exception as e:
        print("Planner Error:", e)
        return {
            "steps": [
                {"tool": "faq_search", "arguments": {"query": user_input}}
            ]
        }