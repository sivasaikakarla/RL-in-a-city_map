import numpy as np

def solve_gridworld():
    # --- 1. INITIALIZATION ---
    # Set grid size (4x4)
    N = 4
    # Initialize value function V(s) = 0 for all states
    V = np.zeros((N, N))
    
    # Hyperparameters
    gamma = 1.0        # Discount factor (no discounting)
    theta = 1e-4       # Convergence threshold
    reward = -1.0      # Reward for each move
    
    # Possible actions: (row_change, col_change)
    # Up, Down, Left, Right
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    iteration = 0
    
    # --- 2. ITERATIVE POLICY EVALUATION ---
    while True:
        # Track maximum changes in values for this iteration
        delta = 0
        # Create a copy of current value function (Synchronous update)
        V_new = np.copy(V)
        
        # Loop through each state s
        for r in range(N):
            for c in range(N):
                # Terminal state (bottom-right) has reward 0 and no transitions
                # State (3, 3) is index 15
                if r == 3 and c == 3:
                    continue
                
                # compute new value using the Bellman Equation
                v_expected = 0
                for dr, dc in actions:
                    # Determine next state s'
                    next_r = r + dr
                    next_c = c + dc
                    
                    # Handle grid boundaries: if move goes off grid, agent stays in current state
                    if not (0 <= next_r < N and 0 <= next_c < N):
                        next_r, next_c = r, c
                    
                    # Bellman Update: Sum [ P(a|s) * (Reward + gamma * V(s')) ]
                    # Probability P(a|s) is 0.25 for each of the 4 actions
                    v_expected += 0.25 * (reward + gamma * V[next_r, next_c])
                
                # Update the value in our new grid
                V_new[r, c] = v_expected
                
                # Track max change (to see if converged)
                delta = max(delta, np.abs(V[r, c] - V_new[r, c]))
        
        # Set V = V_new (update value function for the next iteration)
        V = V_new
        iteration += 1
        
        # If threshold reached, then stop
        if delta < theta:
            print(f"Converged after {iteration} iterations.")
            break
            
    # --- 3. OUTPUT ---
    # Round to 8 decimal places to match your example format
    print("\nFinal Value Function:")
    print(np.round(V, 8))

if __name__ == "__main__":
    solve_gridworld()