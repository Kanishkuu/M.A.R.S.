# agent/cognitive_modules/explain.py

from groq import Groq
from agent.config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)
MODEL = "llama-3.1-8b-instant"


def explain_decision(drone_state, observations, retrieved, imagined, chosen_action):
    imagined_text = ""
    for a, out in imagined:
        imagined_text += f"\nAction: {a} → Outcome: {out}"

    prompt = f"""
You are an introspection module for a drone agent.

Drone state:
Position: {drone_state.position}
Battery: {round(drone_state.battery,1)}%

Observations:
{observations}

Retrieved memories:
{retrieved}

Imagined futures:
{imagined_text}

Chosen action:
{chosen_action}

Task:
Explain in 2-3 sentences WHY this action was chosen.
Base your explanation ONLY on the imagined outcomes.
No hallucinations.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You explain decisions of agents."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=120
    )

    return response.choices[0].message.content.strip()
