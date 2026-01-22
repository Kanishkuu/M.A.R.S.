# agent/cognitive_modules/reflect.py
from datetime import datetime


def reflect_step(drone_state, memory, outcome):
    """
    Turn one execution outcome into memory.
    Symbolic reflection (no embeddings).
    """

    text = f"Drone {drone_state.id} executed action: {outcome.get('action', 'unknown')}."

    if outcome.get("moved"):
        pos = outcome["new_position"]
        text += f" New position is {pos}."

    if outcome.get("cell_type"):
        text += f" Cell type is {outcome['cell_type']}."

    # --- Generative Reflection (LLM) ---
    # The paper uses LLM to rate importance and synthesize thoughts.
    
    from groq import Groq
    from agent.config import GROQ_API_KEY
    import json
    
    client = Groq(api_key=GROQ_API_KEY)
    MODEL = "llama-3.1-8b-instant"

    prompt = f"""
    Analyze this drone event:
    {text}
    
    1. Rate importance (1-10). 
    - 1=Mundane (hovering, empty space)
    - 5=Interesting (found building)
    - 10=Critical (danger, crash, mission goal failure)
    
    2. Write a concise reflection/insight.
    
    Output JSON:
    {{
        "importance": int,
        "reflection": "string"
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        data = json.loads(response.choices[0].message.content)
        importance = data.get("importance", 1)
        reflection_text = data.get("reflection", text)
    except Exception as e:
        print(f"Reflection LLM failed: {e}")
        importance = 1
        reflection_text = text

    # Store in memory
    memory.add(
        text=reflection_text,
        importance=importance,
        memory_type="reflection"
    )

    return {
        "memory_text": reflection_text,
        "importance": importance,
        "timestamp": datetime.now().isoformat()
    }


def reflect_episode(drone_state, memory, episode_trace):
    """
    Reflect over an entire episode.
    """

    reflections = []
    for step in episode_trace:
        r = reflect_step(drone_state, memory, step)
        reflections.append(r)

    summary = (
        f"Episode ended at position {drone_state.position} "
        f"with battery {round(drone_state.battery, 1)}%."
    )

    memory.add(
        text=summary,
        importance=6,
        memory_type="episode_summary"
    )

    return reflections
