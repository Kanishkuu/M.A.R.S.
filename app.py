import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import time
from datetime import datetime

# Import Agent Modules
from agent.world.airspace import Airspace
from agent.drone_state import DroneState
from agent.memory_structures.associative_memory import AssociativeMemory
from agent.cognitive_modules.perceive import perceive
from agent.cognitive_modules.retrieve import retrieve
from agent.cognitive_modules.llm_plan import llm_plan
from agent.cognitive_modules.imagine import imagine_step
from agent.cognitive_modules.execute import execute_action
from agent.cognitive_modules.reflect import reflect_step

# --- CONFIG ---
st.set_page_config(
    page_title="NEURAL DRONE INTERFACE",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- STYLING (The "Bang") ---
st.markdown("""
<style>
    /* Dark Sci-Fi Theme */
    .stApp {
        background-color: #050505;
        color: #e0e0e0;
    }
    .main-header {
        font-family: 'Segoe UI', sans-serif;
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-weight: 800;
        font-size: 3em;
        margin-bottom: 0px;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .sub-header {
        text-align: center;
        color: #888;
        font-size: 1em;
        margin-bottom: 30px;
        font-family: monospace;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .metric-value {
        font-size: 2em;
        font-weight: bold;
        color: #00ff41;
    }
    .metric-label {
        font-size: 0.8em;
        color: #aaa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    /* Reasoning Box */
    .reasoning-box {
        background-color: #111;
        border-left: 3px solid #00C9FF;
        padding: 15px;
        margin-top: 10px;
        font-family: monospace;
        color: #ccc;
    }
    .memory-tag {
        background-color: #222;
        color: #ffd700;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.8em;
        margin-right: 5px;
        border: 1px solid #ffd700;
    }
</style>
""", unsafe_allow_html=True)

# --- INITIALIZATION ---
if 'init' not in st.session_state:
    st.session_state.init = True
    
    # 1. World
    world = Airspace(width=10, height=10)
    world.get_cell((4, 4)).set_type("residential")
    world.get_cell((7, 2)).set_type("danger")
    world.get_cell((1, 8)).set_type("industrial")
    world.inject_event((7, 2), "High wind", severity=3)
    st.session_state.world = world

    # 2. Agent & Bootstrap
    memory = AssociativeMemory(agent_id="A")
    # Bootstrap Memories (The "Smart" part)
    bootstrap_mems = [
        ("The industrial sector at (1, 8) contains valuable data.", 10.0),
        ("The area around (7, 2) has high wind and is DANGEROUS.", 10.0),
        ("Residential areas are generally safe for navigation.", 5.0)
    ]
    for m, imp in bootstrap_mems:
        memory.add(m, importance=imp)
        
    drone = DroneState(id="A", position=(0, 0), battery=100)
    drone.memory = memory
    
    # Mark start as visited
    world.get_cell((0,0)).has_drone_visited = True
    
    st.session_state.drone = drone
    
    # 3. State
    st.session_state.logs = []
    st.session_state.step_count = 0
    st.session_state.last_thought = None
    st.session_state.auto_run = False

# --- LOGIC ---
def run_step(override_action=None):
    drone = st.session_state.drone
    world = st.session_state.world
    
    # GENERATIVE LOOP
    observations = perceive(drone, world)
    retrieved = retrieve(drone, observations)
    
    if override_action:
        planned_action = override_action
    else:
        planned_action = llm_plan(drone, world, observations, retrieved) # Returns JSON with reasoning
        
    imagined = imagine_step(drone, world, planned_action)
    outcome = execute_action(drone, world, observations, drone.memory, planned_action)
    reflection = reflect_step(drone, drone.memory, outcome)
    
    # UPDATE
    st.session_state.drone = drone
    st.session_state.step_count += 1
    st.session_state.world.step_world()
    
    # LOG
    log_entry = {
        "step": st.session_state.step_count,
        "observations": observations,
        "retrieved": retrieved,
        "plan": planned_action,
        "imagined": imagined,
        "outcome": outcome,
        "reflection": reflection
    }
    st.session_state.logs.insert(0, log_entry)
    st.session_state.last_thought = log_entry

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.title("🎮 MANUAL CONTROL")
    st.markdown("Override Agent Autonomy")
    
    col_x, col_y = st.columns(2)
    with col_x:
        mx = st.number_input("Target X", 0, 9, value=st.session_state.drone.position[0])
    with col_y:
        my = st.number_input("Target Y", 0, 9, value=st.session_state.drone.position[1])
        
    if st.button("FORCE MOVEMENT", type="primary"):
        manual_action = {
            "type": "move", 
            "target": (mx, my), 
            "reasoning": "USER OVERRIDE: Direct Command Received."
        }
        run_step(manual_action)
        st.rerun()

    st.divider()
    if st.button("FORCE RETURN TO BASE"):
        manual_action = {"type": "return", "reasoning": "USER OVERRIDE: Return Command."}
        run_step(manual_action)
        st.rerun()

# --- HEADER ---
st.markdown("<div class='main-header'>Generative Drone</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Autonomous Agent // Memory-Driven // Generative Architecture</div>", unsafe_allow_html=True)

# --- METRICS ---
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{st.session_state.drone.battery:.0f}%</div><div class='metric-label'>Battery Level</div></div>", unsafe_allow_html=True)
with m2:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{st.session_state.drone.position}</div><div class='metric-label'>Global Position</div></div>", unsafe_allow_html=True)
with m3:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{st.session_state.step_count}</div><div class='metric-label'>Mission Steps</div></div>", unsafe_allow_html=True)
with m4:
    if st.button("▶ AGENT AUTONOMOUS STEP", use_container_width=True):
        run_step()
        st.rerun()

st.divider()

# --- MAIN DISPLAY ---
col_map, col_brain = st.columns([1, 1.2])

with col_map:
    st.subheader("🛰️ LIVE TELEMETRY")
    
    # Grid Viz
    w = st.session_state.world
    drone_pos = st.session_state.drone.position
    
    map_matrix = [[0]*10 for _ in range(10)]
    annotations = []
    
    for x in range(10):
        for y in range(10):
            # Matrix is row, col -> y, x
            cell = w.get_cell((x, y))
            val = 0.1 # empty
            font_size = 14
            
            if (x,y) == drone_pos:
                val = 1.0
                annotations.append(dict(x=x, y=y, text="🚁", showarrow=False, font=dict(size=24)))
            elif cell.type == "danger":
                val = 0.3
                annotations.append(dict(x=x, y=y, text="⚠️", showarrow=False, font=dict(size=16)))
            elif cell.type == "residential":
                val = 0.5
                annotations.append(dict(x=x, y=y, text="🏠", showarrow=False, font=dict(size=16)))
            elif cell.type == "industrial":
                val = 0.7
                annotations.append(dict(x=x, y=y, text="�", showarrow=False, font=dict(size=16)))
            elif cell.has_drone_visited:
                val = 0.2
                annotations.append(dict(x=x, y=y, text="•", showarrow=False, font=dict(color="#555")))
            
            map_matrix[y][x] = val

    fig = go.Figure(data=go.Heatmap(
        z=map_matrix,
        colorscale="Viridis", 
        showscale=False,
        xgap=1, ygap=1
    ))
    fig.update_layout(
        height=500,
        xaxis=dict(showgrid=False, tickmode='linear', showticklabels=False),
        yaxis=dict(showgrid=False, tickmode='linear', showticklabels=False, autorange='reversed'),
        margin=dict(l=0, r=0, t=0, b=0),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        annotations=annotations
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Status Indicator
    st.markdown("""
        <div style='display: flex; justify-content: space-between; background: rgba(0,255,65,0.1); padding: 10px; border-radius: 5px; margin-top: 10px;'>
            <span style='color: #00ff41;'>● SYSTEM ONLINE</span>
            <span style='color: #00ff41;'>NEURAL LINK ESTABLISHED</span>
            <span style='color: #00ff41;'>MEMORY SYNCED</span>
        </div>
    """, unsafe_allow_html=True)


with col_brain:
    st.subheader("🧠 CORTEX ACTIVITY")
    
    if st.session_state.last_thought:
        t = st.session_state.last_thought
        
        # 1. PERCEPTION
        with st.container():
            st.caption("PHASE 1: PERCEPTION")
            obs_text = " • ".join(t['observations']) if t['observations'] else "No significant visual inputs."
            st.info(f"👁️ **SEEN:** {obs_text}")
            
        # 2. RETRIEVAL & PLAN
        with st.container():
            st.caption("PHASE 2: MEMORY & REASONING")
            
            # Memories
            if t['retrieved']:
                st.markdown("**Retrieved Context:**")
                for r in t['retrieved']:
                     st.markdown(f"<span class='memory-tag'>MEMORY</span> {r}", unsafe_allow_html=True)
            
            # Reasoning (The "Smart" Part)
            plan = t['plan']
            reasoning = plan.get('reasoning', "Analysing parameters...")
            action = f"{plan.get('type').upper()} {plan.get('target', '')}"
            
            st.markdown(f"<div class='reasoning-box'><b>🤖 AGENT THOUGHT:</b><br>{reasoning}</div>", unsafe_allow_html=True)
            st.success(f"**⚡ DECISION:** {action}")

        # 3. REFLECTION
        with st.container():
            st.caption("PHASE 3: REFLECTION")
            ref = t['reflection']
            st.markdown(f"> *{ref['memory_text']}*")
            st.progress(ref['importance']/10, text=f"Event Importance: {ref['importance']}/10")

    else:
        st.markdown("""
        <div style='text-align: center; color: #666; padding: 50px;'>
            SYSTEM STANDBY<br>
            <i>Waiting for mission start command...</i>
        </div>
        """, unsafe_allow_html=True)

# --- MEMORY LOG ---
st.divider()
st.subheader("📜 MEMORY STREAM")
if st.session_state.logs:
    for i, log in enumerate(st.session_state.logs):
        with st.expander(f"Step {log['step']}: {log['plan'].get('type').upper()}", expanded=(i==0)):
            st.write(log['reflection']['memory_text'])
