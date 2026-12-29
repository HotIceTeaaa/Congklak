import Game_Congklak
import time

env = Game_Congklak.env(render_mode="human")
env.reset(seed=42)
actions = [0, 7, 1, 7, 1, 4, 0, 7, 2, 4, 4, 6, 7, 0, 1, 4, 5, 5, 6, 7, 5, 7, 6, 7, 3, 5, 1, 4, 6, 7, 4, 7, 6, 7, 2, 2, 7, 6, 7, 1, 7, 6, 7, 5, 7, 6, 7, 0, 7, 1, 7, 6, 7, 3, 7, 6, 7, 4, 7, 5, 7, 6, 7]

for agent in env.agent_iter():
    observation, reward, termination, truncation, info = env.last()

    if termination or truncation:
        action = None
    else:
        # this is where you would insert your policy
        if len(actions) != 0:
            action = actions.pop(0)
        else:
            action = int(input("Whats the next action?"))
        
    env.step(action)
    #time.sleep(1)

env.close()


