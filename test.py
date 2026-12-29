"""arr = "7   7   7   7   7   7   7"

ar1 = "90"
ar2 = "7   7   7   7   7   7   7"
ar3 = "90"
ar4 = "1"

print(f"{ar2:^40}")
print(f"{ar1:<20}{ar3:>20}")
print(f"{arr:^40}")
print()
print(f"{ar4:^40}")"""

"""import torch 

print(torch.cuda.is_available())"""

import numpy as np
import math
import torch

from Congklak import Congklak
from MCTS import MCTSParallel
from Network import ResNet

PLAYER_1_WIN_INDEX = 0
DRAW_INDEX = 1
PLAYER_NEG_1_WIN_INDEX = 2

class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []        # not needed here
        self.root = None
        self.node = None
        self.game_length = 1    # not needed here

def ELO2CompetitivePlay(game, args, prevMCTS, currentMCTS, res, player):
    spGames = [SPG(game) for spg in range(10)]

    while len(spGames) > 0:
        states = np.stack([spg.state for spg in spGames])
        neutral_states = game.change_perspective(states, player)
        
        if player == 1:
            currentMCTS.search(neutral_states, spGames, useNoise=False)
        elif player == -1:
            prevMCTS.search(neutral_states, spGames, useNoise=False)
        
        for i in range(len(spGames))[::-1]:
            spg = spGames[i]
            
            root_child_visit_count = np.zeros(game.action_size)
            for child in spg.root.children:
                root_child_visit_count[child.action_taken] = child.visit_count

            action = int(np.argmax(root_child_visit_count))
            spg.state = game.get_next_state(spg.state, action, player)
            value, is_terminal = game.get_value_and_terminated(spg.state, player)

            if is_terminal:
                if value == 0:      # if game results in a draw
                    res[DRAW_INDEX] += 1
                elif value == 1:    # if game results in a win
                    if player == 1:
                        res[PLAYER_1_WIN_INDEX] += 1
                    elif player == -1:
                        res[PLAYER_NEG_1_WIN_INDEX] += 1

                del spGames[i]
                
        player = game.get_opponent(player)

def calculateELO2(prevModel, prevModelElo, currentModel, args): 
    game = Congklak()
    prevMCTS = MCTSParallel(game, args, prevModel)
    currentMCTS = MCTSParallel(game, args, currentModel)

    # player -1 win count not needed here
    res = [0,0,0]       

    # setengan competitive playnya diawali dengan player 1, sisanya -1
    ELO2CompetitivePlay(game, args, prevMCTS, currentMCTS, res, player=1)
    ELO2CompetitivePlay(game, args, prevMCTS, currentMCTS, res, player=-1)

    print(res)
    
    # tally results and calculate elo
    player1_win_count = res[PLAYER_1_WIN_INDEX]
    player1_draw_count = res[DRAW_INDEX]

    print(player1_win_count)
    print(player1_draw_count)

    score = (player1_win_count + 0.5 * player1_draw_count) / 20

    print(score)

    # prevents devided by 0, score is recomputed using heuristics
    if score == 1.0:
        score = (player1_win_count + 0.5 + 0.5 * player1_draw_count) / (20 + 1)

    print(score)

    a = score / (1 - score)
    print(a)
    b = math.log(a, 10)
    print(b)
    c = 400 * b
    currentModelElo = prevModelElo + c

    return currentModelElo

device = "cuda" if torch.cuda.is_available() else "cpu"
game = Congklak()

prevModel = ResNet(game, 9, 128, device)
prevModel.load_state_dict(torch.load("model_weights/Baseline/Iter0.pt", map_location=device))
prevModel.eval()

currentModel = ResNet(game, 9, 128, device)
currentModel.load_state_dict(torch.load("model_weights/Baseline/Iter1.pt", map_location=device))
currentModel.eval()

args = {
    'run_name': "Baseline",
    'num_searches': 600,        # 600
    'num_iterations': 30,        # 8 
    'num_total_games': 500, # 500
    'num_parallel_games': 125,  # 125
    'num_parallel_games_for_elo': 100,   # 100
    'num_cpu_cores': 4, #4
    'num_epochs': 4,
    'batch_size': 128, #128
    'cpuct': 2,
    'temperature': 1.25,
    'dirichlet_epsilon': 0.25,
    'dirichlet_alpha': 0.3
}

print(calculateELO2(prevModel, 950, currentModel, args))