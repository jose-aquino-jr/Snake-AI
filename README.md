# 🐍 Snake AI — Deep Q-Learning

An implementation of **Deep Q-Learning (DQN)** where an AI agent learns to play the classic **Snake** game from scratch.

The agent starts with random actions and gradually learns optimal strategies using reinforcement learning.

<p align="center">
  <img src="assets/demo.gif" width="420">
</p>

---

# 🚀 Quick Start

Clone the repository:

```bash
git clone https://github.com/seu-usuario/snake-ai.git
cd snake-ai
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

Windows

```
venv\Scripts\activate
```

Linux / macOS

```
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start training:

```bash
python train.py
```

Watch the trained AI:

```bash
python main.py
```

---

# 🧠 How It Works

The agent learns using **Deep Q-Learning**, where a neural network approximates the Q-value function.

State → Neural Network → Q-values → Action

The agent balances **exploration** and **exploitation** using an epsilon-greedy strategy.

---

# 📊 State Representation

The environment provides **10 features** describing the current game state.

| Feature      | Description                 |
| ------------ | --------------------------- |
| food_dx      | Relative X distance to food |
| food_dy      | Relative Y distance to food |
| dir_up       | Current direction           |
| dir_right    | Current direction           |
| dir_down     | Current direction           |
| dir_left     | Current direction           |
| danger_up    | Collision risk              |
| danger_right | Collision risk              |
| danger_down  | Collision risk              |
| danger_left  | Collision risk              |

---

# 🎮 Action Space

The agent can choose between three actions:

```
0 → move forward
1 → turn left
2 → turn right
```

---

# 🏗️ Neural Network

```
Input Layer (10)
↓
Fully Connected (128)
↓
ReLU
↓
Fully Connected (128)
↓
ReLU
↓
Output Layer (3 Q-values)
```

---

# 🧠 Reinforcement Learning Setup

Reward system:

```
+10  eat food
-10  collision
-0.1 each step
```

Training techniques used:

* Experience Replay
* Epsilon-Greedy Exploration
* Target Network
* Batch Training

---

# 📂 Project Structure

```
snake-ai/
│
├── snake_game.py      # Game environment
├── dqn_agent.py       # DQN agent implementation
├── train.py           # Training loop
├── main.py            # Interactive interface
│
├── models/            # Saved models
├── assets/            # Images and GIFs
└── requirements.txt
```

---

# 📈 Training Results

<p align="center">
  <img src="training_history.png" width="800">
</p>

The graph shows the improvement of the agent over training episodes.

---

# 🎮 Manual Play

You can play the game yourself.

Controls:

```
Arrow Keys → Move
ESC → Exit
```

---

# 🔮 Future Improvements

* Double DQN
* Dueling DQN
* Prioritized Replay
* GPU training
* Web visualization

---

# 📜 License

MIT License
