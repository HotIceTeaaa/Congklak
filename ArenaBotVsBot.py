import numpy as np
import torch

from MCTS import MCTS
from Congklak import Congklak
from Network import ResNet

PLAYER_1_WIN_INDEX = 0
DRAW_INDEX = 1
PLAYER_NEG_1_WIN_INDEX = 2

PLAYER_1_FIRST_INDEX = 0
PLAYER_NEG_1_FIRST_INDEX = 1

PLAYER_1_FIRST_AND_WON_INDEX = 0
PLAYER_NEG_1_FIRST_AND_WON_INDEX = 1
    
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#no noise at all that includes temperature and dirichlet
args = {
    'num_arena_fights': 10,
    'cpuct': 2,
    'num_searches': 600,
    'network1_weights': "model_weights/Baseline/Iter1.pt",
    'networkNEG1_weights': "model_weights/Baseline/Iter2.pt",
}

res = [0,0,0]
start_first_count = [0,0]
start_first_and_won_count = [0,0]

for _ in range(args['num_arena_fights']):
    player = 1 if np.random.random() < 0.5 else -1
    didPlayer1StartFirst = player == 1

    if player == 1:
        start_first_count[PLAYER_1_FIRST_INDEX] += 1
    elif player == -1:
        start_first_count[PLAYER_NEG_1_FIRST_INDEX] += 1

    game = Congklak()
    state = game.get_initial_state()

    model1 = ResNet(game, 9, 128, device)
    model1.load_state_dict(torch.load(args['network1_weights'], map_location=device))
    model1.eval()

    modelNEG1 = ResNet(game, 9, 128, device)
    modelNEG1.load_state_dict(torch.load(args['networkNEG1_weights'], map_location=device))
    modelNEG1.eval()

    player1 = ArenaAgent(model1, game, args)
    playerNEG1 = ArenaAgent(modelNEG1, game, args)

    while True:
        neutral_state = game.change_perspective(state, player)
        print("player1 is playing" if player == 1 else "player-1 is playing")
        action = player1.run(neutral_state) if player == 1 else playerNEG1.run(neutral_state)
        state = game.get_next_state(state, action, player)

        value, is_terminal = game.get_value_and_terminated(state, player)
        print(state)

        if is_terminal:
            if value == 1:
                if player == 1:
                    res[PLAYER_1_WIN_INDEX] += 1
                    if didPlayer1StartFirst: 
                        start_first_and_won_count[PLAYER_1_FIRST_AND_WON_INDEX] += 1
                else:
                    res[PLAYER_NEG_1_WIN_INDEX] += 1
                    if not didPlayer1StartFirst: 
                        start_first_and_won_count[PLAYER_NEG_1_FIRST_AND_WON_INDEX] += 1
            elif value == 0:
                res[DRAW_INDEX] += 1

            break

        player = game.get_opponent(player)

print(res)
print(start_first_count)
print(start_first_and_won_count)

            
"""
Hasil <model1> <model-1> 
<res> 
<start_first_count>
<start_first_and_won_count>

Hasil 0 1
[0, 0, 10]
[4, 6]
[0, 6]

Hasil 1 2
[5, 0, 5]
[5, 5]
[5, 5]

Haisl 2 3
[5, 0, 5]
[5, 5]
[5, 5]
"""