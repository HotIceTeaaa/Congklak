import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F
from multiprocessing import Queue, Process
import random
import math
import os
import time

SKIP_INDEX = 16
SKIP_ACTION = 7
ENEMY_HOME_IDX = 15
OUR_HOME_IDX = 7
PLAYER_1_WIN_INDEX = 0
DRAW_INDEX = 1
PLAYER_NEG_1_WIN_INDEX = 2

class Congklak:
    def __init__(self):
        self.action_size = 8
        
    def __repr__(self):
        return "Congklak"
        
    def get_initial_state(self):
        return np.array([7, 7, 7, 7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7, 0, 0])
    
    def get_next_state(self, state, action, player):
        """
        state is the board based on the current players prespective

        assertations should not error if valid moves are implemented correctly
        """
        
        # flip the board so everything is based on player == 1 prespective
        if player == -1:
            state = self.change_perspective(state, player=-1)

        skip_status = bool(state[SKIP_INDEX])
        # IF their action is to skip their turn
        if action == SKIP_ACTION:   
            # if the sum of shells > 0 OR skip status in state is False, then player cannot skip
            our_sum = np.sum(state[0:7])
            assert our_sum == 0 or skip_status, "Cant skip, still have a valid move"

            # edge case: if enemy doesnt have shells to move
            their_sum = np.sum(state[8:15])
            if their_sum == 0:
                state[SKIP_INDEX] = 1   # skip index stays 1, meaning the enemy (next to move) will be skipped
            else:
                state[SKIP_INDEX] = 0   # current player has been skipped, skip index set to 0

            # flip the board again to return to its original prespective before returning
            if player == -1:
                state = self.change_perspective(state, player=-1)
            
            return state

        # IF action is to NOT skip their turn
        else:           
            assert not skip_status, "You need to skip"
            assert state[action] > 0, "cell is empty"

            board_idx = action

            while True:
                shells_left = state[board_idx]      # grab the shells 
                state[board_idx] = 0             # remove shells from cell we just grabbed 
                for i in range(shells_left):
                    board_idx += 1              # pointing towards the next cell

                    if board_idx == ENEMY_HOME_IDX:               
                        board_idx += 1     
                    if board_idx == SKIP_INDEX:              # if next idx is 16 (oob)
                        board_idx = 0                    # wrap back to idx 0

                    state[board_idx] += 1          # deposit one shell
                    
                if board_idx == OUR_HOME_IDX:       
                    state[SKIP_INDEX] = 1        # next player's turn will be skipped

                    # flip the board again to return to its original prespective before returning
                    if player == -1:
                        state = self.change_perspective(state, player=-1)

                    return state

                if state[board_idx] == 1:        # if the last cell we already deposited a shell into (the cell we landed on) is empty (now 1)
                    if board_idx in [0, 1, 2, 3, 4, 5, 6] and state[14 - board_idx] > 0:       # if landed on our territory AND there are shells from enemy territory
                        total_shells = state[board_idx] + state[14 - board_idx]    
                        state[OUR_HOME_IDX] += total_shells     
                        state[board_idx] = 0           
                        state[14 - board_idx] = 0

                    # if landed on our territory but shells from enemy territory is empty, we end turn 
                    # if landed on enemy territory we do nothing, end turn

                    # edge case: if enemy doesnt have shells to move
                    their_sum = np.sum(state[8:15])
                    if their_sum == 0:
                        state[SKIP_INDEX] = 1   # set skip index to 1, meaning the enemy (next to move) will be skipped

                    # flip the board again to return to its original prespective before returning
                    if player == -1:
                        state = self.change_perspective(state, player=-1)
                        
                    return state  

                # if the last cell we already deposited a shell into (the cell we landed on) is NOT empty we continue picking up shells  
                else:                           
                    continue
                    
    def get_valid_moves(self, state):
        valids = np.zeros(self.action_size)
        
        if state[SKIP_INDEX] == 1:
            valids[SKIP_ACTION] = 1
        else:
            # self.action_size - 1 because skip action already accounted for
            for i in range(self.action_size - 1):
                if state[i] > 0: 
                    valids[i] = 1
        return valids
    
    def check_win(self, state, player):    
        if player == 1:
            return state[OUR_HOME_IDX] > state[ENEMY_HOME_IDX]
        return state[ENEMY_HOME_IDX] > state[OUR_HOME_IDX]
    
    def check_draw(self, state):
        return state[OUR_HOME_IDX] == state[ENEMY_HOME_IDX]
    
    def is_over(self, state):
        our_sum = np.sum(state[0:7])
        their_sum = np.sum(state[8:15])

        return our_sum + their_sum == 0
    
    def get_value_and_terminated(self, state, player):
        if self.is_over(state):
            if self.check_win(state, player):
                return 1, True
            if self.check_draw(state):
                return 0, True
            return -1, True # lost
        
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        if player == -1:
            # sometimes the state are sent in batches (for data parallelism) sometimes its not
            if len(state.shape) == 1:
                skip = np.array([state[SKIP_INDEX]])
                new_state = state[:SKIP_INDEX]
                new_state = np.roll(new_state, 8)
                new_state = np.append(new_state, skip)
            else:
                skip = state[:, -1:]     
                new_state = state[:, :-1]          
                new_state = np.roll(new_state, 8, axis=1)
                new_state = np.concatenate((new_state, skip), axis=1)

            return new_state
        
        else:
            return state    # unchanged if player == 1
    
    def get_encoded_state(self, state):
        return state.astype(np.float32)
    
    def toTerminal(self, state):
        ourTerritory = state[0:OUR_HOME_IDX]
        ourHome = state[OUR_HOME_IDX]
        theirTerritory = state[8:15]
        theirHome = state[15]
        skipIndicator = state[SKIP_INDEX]
        
        ourTerritory = ourTerritory[::-1]
        ourTerritory = '   '.join(str(x) for x in ourTerritory)
        ourHome = str(ourHome)
        theirTerritory = '   '.join(str(x) for x in theirTerritory)
        theirHome = str(theirHome)
        skipIndicator = str(skipIndicator)
        indexHelper = "6   5   4   3   2   1   0"

        print(f"{theirTerritory:^40}")
        print(f"{ourHome:<20}{theirHome:>20}")
        print(f"{ourTerritory:^40}")
        print(f"{indexHelper:^40}")
        print()
        print(f"{skipIndicator:^40}")
    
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
}

res = [0,0,0]

for _ in range(args['num_arena_fights']):
    player = int(input("Who plays first 1/-1: "))
    game = Congklak()
    state = game.get_initial_state()

    player1 = HumanAgent(game)
    player2 = HumanAgent(game)

    while True:
        neutral_state = game.change_perspective(state, player)
        print("player1 is playing" if player == 1 else "player-1 is playing")
        action = player1.run(neutral_state) if player == 1 else player2.run(neutral_state)
        state = game.get_next_state(state, action, player)

        value, is_terminal = game.get_value_and_terminated(state, player)

        if is_terminal:
            if value == 1:
                if player == 1:
                    res[0] += 1
                else:
                    res[2] += 1
            elif value == -1:
                if player == 1:
                    res[2] += 1
                else:
                    res[0] += 1
            else:
                res[1] += 1

            break

        player = game.get_opponent(player)


print(res)

            

