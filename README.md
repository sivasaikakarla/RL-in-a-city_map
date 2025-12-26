# Car Navigation (Reinforcement Learning)

An interactive autonomous driving simulation where a car learns to navigate complex paths using **Deep Q-Network (DQN)** reinforcement learning. Built with **PyTorch** for the neural engine and **PyQt6** for the physics and visualization.

---

## 🚀 Overview

This project demonstrates how an agent can learn spatial awareness and navigation through trial and error. The car uses seven radial distance sensors to "see" its environment and is rewarded for reaching targets while being penalized for crashing into walls (dark areas).

## 🛠 Features

* **DQN Implementation:** Uses a Deep Q-Network with a Target Network to stabilize training.
* **Dynamic Environments:** Load any image as a map; white pixels represent drivable roads, and dark pixels represent obstacles.
* **Prioritized Replay:** A custom dual-buffer system that separates high-reward "successful" experiences from "failure" experiences to accelerate convergence.
* **Live Metrics:** Real-time reward tracking and an epsilon decay monitor.
* **Model Persistence:** Save and load the best-performing models to demonstrate inference without training.

---

## 🔧 Core Logic & Fixes

To ensure the agent learns effectively, several critical components were optimized:

### 1. Physics & Perception

* **Sensor Range:** Increased `SENSOR_DIST` and adjusted `SENSOR_ANGLE` to give the car enough "reaction time" to plan turns before hitting boundaries.
* **Action Space:** Five distinct actions (Left, Straight, Right, Sharp Left, Sharp Right) allow the car to handle both gentle curves and 90-degree turns.

### 2. Hyperparameter Tuning

* **Learning Rate ():** Optimized to  to prevent the network from diverging or "forgetting" previously learned paths.
* **Epsilon Strategy:** Starts at  (full exploration) and decays over time, ensuring the agent thoroughly explores the map before relying on its policy.
* **Batch Size:** Tuned for a balance between gradient stability and training speed.

### 3. "Load Best Model" Feature

The application automatically tracks the highest score achieved during a session.

* **Saving:** The weights are saved to `best_driving_model.pth` whenever a new peak performance is reached.
* **Loading:** By clicking "Load Best Model," the system enters **Inference Mode**, setting . This forces the car to use its pure learned knowledge without taking random exploratory risks.

---

## 📦 Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/car-navigation-rl.git
cd car-navigation-rl

```


2. **Install dependencies:**
```bash
pip install torch pyqt6 numpy

```


3. **Run the application:**
```bash
python main.py

```



---

## 🎮 How to Use

1. **Place the Car:** Click on any white path on the map.
2. **Set Targets:** Left-click to place one or more targets in sequence.
3. **Finish Setup:** Right-click to confirm the targets.
4. **Start Training:** Press **Space** or click the "Start" button.
5. **Evaluate:** Once the car starts reaching targets consistently, use the **Load Best Model** button to see the "Expert" agent in action.

---

## 📊 Reward Structure

* **Positive Reward (+100):** Successfully reaching a target.
* **Negative Reward (-100):** Crashing into an obstacle.
* **Distance Reward:** A continuous reward based on the reduction of distance to the target.
* **Step Penalty (-0.1):** Encourages the car to find the most efficient path quickly.

Would you like me to add a section explaining how to create custom map images for this simulation?
