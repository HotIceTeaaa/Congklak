import numpy as np
import torch

from MCTS import MCTS
from Congklak import Congklak
from Network import ResNet
    
class ArenaAgent:
    def __init__(self, model, game, args):
        self.model = model
        self.game = game
        self.args = args
        self.mcts = MCTS(self.game, self.args, self.model)

    def run(self, state):      
        policy = self.mcts.search(state, useNoise=False)

        valid_moves = self.game.get_valid_moves(state)
        policy *= valid_moves
        policy /= np.sum(policy)

        #during match play temp should be 0 therefore use argmax
        action = int(np.argmax(policy))

        return action
    
class HumanAgent:
    def __init__(self, game):
        self.game = game

    def run(self, neutral_state):   
        valids = game.get_valid_moves(neutral_state)
        game.toTerminal(neutral_state)
        print()

        while True:
            try:
                action = int(input("What action? Press 7 for skip: "))
                if valids[action] == 1:
                    break
                else:
                    print("Invalid, try again")
            except:
                print("Invalid, try again")

        return action

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#no noise at all that includes temperature and dirichlet
args = {
    'num_arena_fights': 10,
    'cpuct': 2,
    'num_searches': 600,
    'network_weights': "model_weights/Baseline/Iter0.pt",
}

res = [0,0,0]

for _ in range(args['num_arena_fights']):
    print("Humans play as player 1")
    player = int(input("Who plays first 1/-1: "))
    game = Congklak()
    state = game.get_initial_state()

    model = ResNet(game, 9, 128, device)
    model.load_state_dict(torch.load(args['network_weights'], map_location=device))
    model.eval()

    player1 = HumanAgent(game)
    player2 = ArenaAgent(model, game, args)

    while True:
        neutral_state = game.change_perspective(state, player)
        print("player1 is playing" if player == 1 else "player-1 is playing")
        action = player1.run(neutral_state) if player == 1 else player2.run(neutral_state)
        print(f"action taken: {action}")
        state = game.get_next_state(state, action, player)

        value, is_terminal = game.get_value_and_terminated(state, player)

        if is_terminal:
            if value == 1:
                if player == 1:
                    res[0] += 1
                else:
                    res[2] += 1
            elif value == 0:
                res[1] += 1

            break

        player = game.get_opponent(player)


print(res)

            

