from groq import Groq
from agent.config import GROQ_API_KEY
from agent.cognitive_modules.imagine import imagine_step
import json

client = Groq(api_key=GROQ_API_KEY)
MODEL = "llama-3.1-8b-instant"

ACTIONS = ["move", "return", "charge"]


def build_structured_state(drone_state, observations):
    """
    Symbolic world state (like Stanford persona scratch space)
    """
    return {
        "position": drone_state.position,
        "battery": round(drone_state.battery, 2),
        "at_base": drone_state.position == (0, 0),
        "recent_history": getattr(drone_state, 'recent_history', []),
        "observations": observations
    }


def build_prompt(state, imagined_outcomes, retrieved_memories):
    """
    This is the cognitive deliberation prompt.
    Equivalent to Stanford's GPT planning prompt.
    """

    memory_text = "\n".join(
        f"- {m}" for m in retrieved_memories[:5]
    ) if retrieved_memories else "None"

    prompt = f"""
You are an autonomous drone planning agent.

Your mission:
- EXPLORE the grid to find new cell types.
- Avoid dangerous areas (like 'danger' or high wind zones).
- Manage battery:
    - If Battery > 40%: Take risks and EXPLORE.
    - If Battery < 20%: Return to (0,0) to charge.
- AVOID REPETITION: Do not go back to cells you visited in the last 3-5 steps unless stuck.
- SPATIAL AWARENESS: The grid is 10x10. (0,0) is far from (7,7).
- DANGER LOGIC: Only avoid "Dangerous" locations if they are VERY CLOSE (within 2 cells). If a danger is at (7,2) and you are at (0,0), you are SAFE.
- Use your MEMORY to make smart decisions.

Current symbolic state:
{json.dumps(state, indent=2)}

Predicted outcomes of each action:
{json.dumps(imagined_outcomes, indent=2)}

Relevant episodic memory (PAY ATTENTION TO THIS):
{memory_text}

Deliberation instructions:
1. Analyze your memories. Do they warn you of danger? Do they suggest where to go?
2. Compare the predicted outcomes.
3. If you have a memory of danger at a location, CHECK DISTANCE. If it is > 3 cells away, ignore it for now.
4. If you have a memory of value at a location, try to go there if safe.
5. CHECK YOUR RECENT HISTORY. If you were just at (x,y), do not go back there immediately.
6. In your "reasoning", EXPLICITLY MENTION specific memories you used (e.g., "Because I remember X...").
7. Choose the best action.

Output format:
Return JSON ONLY.
{{
    "reasoning": "Detailed explanation of why this action was chosen based on memory and state.",
    "action_type": "move", 
    "target_coordinates": [x, y]   // Required if action_type is "move"
}}

OR for other actions:
{{
    "reasoning": "...",
    "action_type": "return" // or "charge"
}}
"""

    return prompt


def llm_plan(drone_state, world, observations, retrieved_memories):
    """
    Main cognitive planner.
    This is your Stanford plan.py equivalent.
    """

    # 1. Build symbolic state
    state = build_structured_state(drone_state, observations)

    # 2. Imagine futures (internal world model)
    imagined_outcomes = {}
    
    # 2a. Generate candidates
    candidates = []
    
    # Add scalar actions
    candidates.extend(["return", "charge"])

    # Add specific move actions
    neighbors = world.neighbors(drone_state.position)
    for n in neighbors:
        candidates.append({"type": "move", "target": n})

    # 2b. Simulate each
    for act in candidates:
        # Key for LLM to read
        if isinstance(act, dict) and act["type"] == "move":
            key = f"move_to_{act['target']}"
        else:
            key = act
            
        imagined_outcomes[key] = imagine_step(
            drone_state, world, act
        )

    # 3. Build deliberation prompt
    # Update prompt instructions to list dynamic keys
    prompt = build_prompt(
        state,
        imagined_outcomes,
        retrieved_memories
    )
    
    # Append valid action list to prompt dynamically
    valid_keys = list(imagined_outcomes.keys())
    prompt += f"\nValid Actions: {valid_keys}\nChoose one of the Valid Actions."

    # 4. Call LLM
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a rational planning agent."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,     # Slight creativity to avoid loops
            response_format={"type": "json_object"},
            max_tokens=200
        )
        content = response.choices[0].message.content
        data = json.loads(content)
        
        action_type = data.get("action_type", "idle").strip().lower()
        target_coords = data.get("target_coordinates", None)
        reasoning = data.get("reasoning", "No reasoning provided.")
        
    except Exception as e:
        print(f"LLM Plan Error: {e}")
        action_type = "idle"
        target_coords = None
        reasoning = f"Systems Error: {str(e)}"

    # 5. Construct Action Object
    final_action = {"type": action_type}
    
    if action_type == "move" and target_coords:
        # Validate coordinates
        if isinstance(target_coords, list) and len(target_coords) == 2:
            final_action["target"] = tuple(target_coords)
        else:
            final_action["type"] = "idle"
            reasoning += " (Invalid Coordinates)"
            
    elif action_type in ["return", "charge"]:
        pass # type is already set
        
    else:
        final_action["type"] = "idle"
    
    # Attach reasoning to action object for the UI to read
    final_action["reasoning"] = reasoning
    
    return final_action
