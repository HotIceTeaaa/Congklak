import numpy as np
import math

from MCTS import MCTSParallel
from Congklak import Congklak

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

def ELO1CompetitivePlay(game, args, currentMCTS, res, res2, initPlayer):
    player = initPlayer
    
    spGames = []
    shellCountArr = [7,8,9]
    for spg in range(args['num_parallel_games_for_elo'] // 2):
        shellCount = shellCountArr.pop()
        shellCountArr.append(shellCount)
        spGames.append(SPG(Congklak(7, shellCount)))

    while len(spGames) > 0:
        states = np.stack([spg.state for spg in spGames])
        neutral_states = game.change_perspective(states, player)
        
        # kalo turn punya player 1 (yg punya network)
        if player == 1:
            currentMCTS.search(neutral_states, spGames, useNoise=False)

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
                            if initPlayer == 1:
                                res2[0] += 1
                        elif player == -1:
                            res[PLAYER_NEG_1_WIN_INDEX] += 1
                            if initPlayer == -1:
                                res2[0] += 1

                    del spGames[i]

        # kalo turn punya player -1 (yang g punya network)
        elif player == -1:

            for i in range(len(spGames))[::-1]:
                spg = spGames[i]

                policy = [100.0 / game.action_size for _ in range(game.action_size)]
                policy = np.asarray(policy)
                valid_moves = game.get_valid_moves(neutral_states[i])
                policy *= valid_moves
                #policy /= np.sum(policy)  <-- g perlu sih hasilnya bakal sama

                action = int(np.argmax(policy))
                spg.state = game.get_next_state(spg.state, action, player)
                value, is_terminal = game.get_value_and_terminated(spg.state, player)

                if is_terminal:
                    if value == 0:      # if game results in a draw
                        res[DRAW_INDEX] += 1
                    elif value == 1:    # if game results in a win
                        if player == 1:
                            res[PLAYER_1_WIN_INDEX] += 1
                            if initPlayer == 1:
                                res2[0] += 1
                        elif player == -1:
                            res[PLAYER_NEG_1_WIN_INDEX] += 1
                            if initPlayer == -1:
                                res2[0] += 1

                    del spGames[i]
        
                
        player = game.get_opponent(player)

def ELO2CompetitivePlay(game, args, prevMCTS, currentMCTS, res, res2, initPlayer):
    player = initPlayer

    spGames = []
    shellCountArr = [7,8,9]
    for spg in range(args['num_parallel_games_for_elo'] // 2):
        shellCount = shellCountArr.pop()
        shellCountArr.append(shellCount)
        spGames.append(SPG(Congklak(7, shellCount)))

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
                        if initPlayer == 1:
                            res2[0] += 1
                    elif player == -1:
                        res[PLAYER_NEG_1_WIN_INDEX] += 1
                        if initPlayer == -1:
                            res2[0] += 1

                del spGames[i]
                
        player = game.get_opponent(player)

# this method is only used after the first iteration of training
# beginner agent will sample  actions from a uniform distribution, its elo is 0
def calculateELO1(currentModel, game, args):
    currentMCTS = MCTSParallel(game, args, currentModel) 

    # player -1 win count not needed here
    res = [0,0,0]
    res2 = [0]

    # setengan competitive playnya diawali dengan player 1, sisanya -1
    ELO1CompetitivePlay(game, args, currentMCTS, res, res2, initPlayer=1)
    ELO1CompetitivePlay(game, args, currentMCTS, res, res2, initPlayer=-1)
    
    # tally results and calculate elo
    player1_win_count = res[PLAYER_1_WIN_INDEX]
    player1_draw_count = res[DRAW_INDEX]

    score = (player1_win_count + 0.5 * player1_draw_count) / args['num_parallel_games_for_elo']

    # prevents math domain error, score is recomputed using heuristics
    if score == 1.0 or score == 0.0:
        score = (player1_win_count + 0.5 + 0.5 * player1_draw_count) / (args['num_parallel_games_for_elo'] + 1)

    currentModelElo = 400 * math.log(score / (1 - score), 10)

    return currentModelElo, res2

# this method used to calculate elo after the second iteration of training and upwards
def calculateELO2(prevModel, prevModelElo, currentModel, game, args): 
    prevMCTS = MCTSParallel(game, args, prevModel)
    currentMCTS = MCTSParallel(game, args, currentModel)

    # player -1 win count not needed here
    res = [0,0,0] 
    res2 = [0]    

    # setengan competitive playnya diawali dengan player 1, sisanya -1
    ELO2CompetitivePlay(game, args, prevMCTS, currentMCTS, res, res2, initPlayer=1)
    ELO2CompetitivePlay(game, args, prevMCTS, currentMCTS, res, res2, initPlayer=-1)
    
    # tally results and calculate elo
    player1_win_count = res[PLAYER_1_WIN_INDEX]
    player1_draw_count = res[DRAW_INDEX]

    score = (player1_win_count + 0.5 * player1_draw_count) / args['num_parallel_games_for_elo']

    # prevents math domain error, score is recomputed using heuristics
    if score == 1.0 or score == 0.0:
        score = (player1_win_count + 0.5 + 0.5 * player1_draw_count) / (args['num_parallel_games_for_elo'] + 1)

    currentModelElo = prevModelElo + 400 * math.log(score / (1 - score), 10)

    return currentModelElo, res2