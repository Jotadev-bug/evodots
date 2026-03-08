# 🚀 Project Roadmap: EvoDots Simulator

**Objective:** Develop a lightweight 2D simulation environment to train agents using Reinforcement Learning (RL). This project demonstrates full-stack Machine Learning engineering skills—environment creation, reward shaping, multi-agent training, and visualization—tailored for AI/ML internship applications.

**Estimated Duration:** 1 - 2 weeks (part-time).

---

## 🏗️ Architecture & Tech Stack
* **Language:** Python 3.8+
* **Core RL:** `gymnasium` (Environment API), `stable-baselines3` (PPO Algorithm)
* **Multi-Agent (Phase 4):** `pettingzoo`
* **Rendering & Data:** `pygame` (Simulation), `matplotlib` (Learning curves), `opencv-python` (GIF/Video generation)
* **Workflow:** Jupyter Notebook (Prototyping) -> Modular Python Scripts -> GitHub

---

## 📅 Development Phases

### Phase 1: Foundation & Simple Environment (Days 1-2)
**Goal:** Build the "world" and ensure the basic physics (movement, boundaries) work perfectly before introducing the AI.

* **Setup:** Create a virtual environment and install core dependencies (`pip install gymnasium pygame numpy`).
* **Environment Class:** Create `DotEnv` inheriting from `gymnasium.Env`. Define the `action_space` (Discrete: 4 directions) and `observation_space` (Box: X, Y coordinates).
* **Step Logic:** Implement the `step()` function. Update coordinates based on actions, enforce 10x10 grid boundaries, and check for goal states.
* **Rendering:** Build the `render(mode='human')` method using Pygame. Draw a simple grid, a blue circle for the agent, and a green circle for the goal.
* **Sanity Check:** Write a script taking random actions (`env.action_space.sample()`) to verify that the agent moves, collides properly, and resets upon reaching the target.

### Phase 2: Locomotion & Baseline Training (Days 3-4)
**Goal:** Connect the PPO "brain" to the environment so the agent learns to navigate to a static or random target.

* **SB3 Integration:** Import `stable-baselines3` and wrap the environment using `make_vec_env`.
* **Reward Shaping:** Design a dense reward function. Grant a large bonus (+100) for reaching the goal, a small penalty (-1) per step to encourage speed, and shape the intermediate reward based on the distance to the target.
* **First Training:** Initialize the PPO model (`MlpPolicy`) and train it for 10,000 to 50,000 timesteps. Save the model weights (`model.save()`).
* **Visual Inference:** Load the trained model and run an evaluation loop. Watch the Pygame window to confirm the agent now navigates directly to the goal without random wandering.

### Phase 3: Survival & Curriculum Learning (Days 5-7)
**Goal:** Scale the complexity of the environment and demonstrate Curriculum Learning.

* **Survival Mechanics:** Add an `energy` variable to the agent's state that depletes every step. Change the goal into "food" that restores energy and respawns elsewhere when eaten.
* **Curriculum Learning:** Instead of training a blank-slate agent in this harder environment, load the pre-trained locomotion model from Phase 2 and continue training it on the new survival task.
* **Metrics Tracking:** Use the SB3 `Monitor` wrapper and `matplotlib` to plot "Mean Episodic Reward" versus "Timesteps". Save these plots for your portfolio.

### Phase 4: Multi-Agent Leap & Cooperation (Days 8-10)
**Goal:** Introduce emergent behavior by moving from single-agent to multi-agent RL (a major standout feature for recruiters).

* **API Migration:** Adapt the environment to the `pettingzoo` Parallel API standard.
* **Cooperative Challenge:** Spawn two agents. Introduce a "heavy food" mechanic: a high-reward item that can only be consumed if both agents are on adjacent squares simultaneously.
* **Team Rewards:** Adjust the reward function so both agents share the reward, forcing them to learn to wait for each other and coordinate.
* **Multi-Agent Training:** Train the agents and observe the emergent cooperative strategies.

### Phase 5: Visualization, Polish & Portfolio (Days 11-14)
**Goal:** Package the project professionally so technical recruiters can evaluate it quickly and be impressed by the visual results.

* **Media Generation:** Use `cv2` to capture the Pygame RGB arrays frame-by-frame. Export three key `.mp4` or `.gif` files: Random Agent, Expert Forager, and Cooperative Team.
* **Code Refactoring:** Split notebooks into modular Python files (`env.py`, `train.py`, `evaluate.py`). Add PEP 257 docstrings and format code to PEP 8 standards to show production readiness.
* **The Standout README:** Build a GitHub README featuring project badges, the main GIF at the top, a clear explanation of your RL approach, Matplotlib training curves, and instant setup instructions (`requirements.txt` and run commands).