# M.A.R.S. - Generative Agents Drone 🚁🧠

**Memory-Augmented Robotic System**

> "Not just an autonomous drone, but a conscious agent."

M.A.R.S. is a research-grade implementation of **Generative Agents** (Park et al., 2023) applied to autonomous robotics. Unlike traditional drones that rely on static logic or reactive RL, this agent possesses a persisting **Memory Stream**, capability for **Reflection**, and uses an LLM (Large Language Model) to **Plan** dynamically based on its accumulated experience.

---

## 🌟 Key Capabilities

### 🧠 Cognitive Architecture
The agent implements the full Generative Agents loop:
1.  **Perceive**: Converts raw grid data into semantic observations (e.g., "I see a danger zone at distance 2.0").
2.  **Retrieve**: Queries a Vector Database (Qdrant) to recall relevant past experiences using a relevance capability function ($Score = \alpha_{recency} + \beta_{importance} + \gamma_{relevance}$).
3.  **Plan**: Uses an LLM (Llama 3 via Groq) to deliberate on actions. It considers battery levels, safety memories, and exploration goals.
4.  **Imagine**: Simulates the outcome of potential actions before execution (Internal World Model).
5.  **Reflect**: Synthesizes executed actions into high-level insights, writing them back to long-term memory.

### 🎮 Neural Interface (Dashboard)
A high-fidelity **Streamlit Dashboard** visualizes the agent's "Brain" in real-time.
*   **Live Cortex Scan**: Watch the agent "think" — see the exact memories it retrieved and the reasoning behind its choices.
*   **Heatmap Telemetry**: Visualize the drone's understanding of the world (Visited vs. Unknown).
*   **Manual Override**: A "Human-in-the-Loop" controls allowing you to force specific coordinates. The agent *learns* from your interventions.

### 🔋 "Smart" Behavior
*   **Spatial Reasoning**: Understands grid topology (e.g., "7,7 is far from 0,0").
*   **Dynamic Risk Assessment**: Avoids known danger zones unless necessary.
*   **Battery Management**: Aggressively explores when battery > 40%, creates safe return plans when < 20%.
*   **Anti-Loop Logic**: Remembers recent path history to avoid repetitive behaviors.

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.10+
*   Groq API Key (for the LLM brain)

### Installation
1.  Clone the repository:
    ```bash
    git clone https://github.com/Kanishkuu/M.A.R.S..git
    cd M.A.R.S.
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Configure Environment:
    Create a `.env` file and add your Groq API key:
    ```env
    GROQ_API_KEY=gsk_...
    ```

### Running the Dashboard
Launch the Neural Interface:
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 📂 Project Structure

*   `app.py`: The Streamlit dashboard and main entry point.
*   `simulate.py`: CLI-based simulation runner.
*   `agent/`: Core agent logic.
    *   `cognitive_modules/`: The brain (`perceive`, `retrieve`, `llm_plan`, `reflect`, `imagine`).
    *   `memory_structures/`: Associative Memory and Vector Store interface.
    *   `world/`: The simulation environment (`Airspace`, `Cell`).

---

## 🎥 Demo Walkthrough

1.  **Start the App**: Watch the "Neural Link Established" status.
2.  **Autonomous Mode**: Click "Agent Autonomous Step". Observe the "Reasoning" box citing specific memories (e.g., "Avoiding (7,2) because it is dangerous").
3.  **Manual Intervention**: Use the sidebar to force the drone into a new sector.
4.  **Memory Inspection**: Scroll to the bottom to see how the agent "remembered" your manual command.

---

*Built for the Future of Autonomous Agents.*
