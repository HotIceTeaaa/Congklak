import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F
from multiprocessing import Queue, Process
import random
import math
import os
import time
torch.manual_seed(0)

SKIP_INDEX = 16
SKIP_ACTION = 7
ENEMY_HOME_IDX = 15
OUR_HOME_IDX = 7
PLAYER_1_WIN_INDEX = 0
DRAW_INDEX = 1
PLAYER_NEG_1_WIN_INDEX = 2

def get_unique_filename(directory, base_name, extension=None):
    """
    Generate a unique filename by appending HHMMSS timestamp if file exists
    """
    # Construct the full path
    if extension is not None:
        full_path = os.path.join(directory, f"{base_name}.{extension}")
    else:
        full_path = os.path.join(directory, base_name)
    
    # Check if file exists
    if os.path.exists(full_path):
        # Get current time in HHMMSS format
        timestamp = time.strftime("%H%M%S")

        # Create new filename with timestamp
        new_base_name = f"{base_name}_{timestamp}"

        if extension is not None:
            new_full_path = os.path.join(directory, f"{new_base_name}.{extension}")
        else:
            new_full_path = os.path.join(directory, new_base_name)

        return new_full_path
    else:
        return full_path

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
    
if __name__ == '__main__':
    congklak = Congklak()
    state = np.array([8, 8, 8, 8, 8, 8, 8, 8, 2, 2, 2, 2, 2, 2, 2, 2, 1])
    arr = congklak.change_perspective(state, -1)
    print(arr)

"""
Tes game logic sendiri
- play (gerakin sheels sama activate skip index pas masuk home) - clear
    np.array([7, 7, 7, 7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7, 0, 0]) action 1 player 1 [ 8  0  8  8  8  8  8 10  0  8  8  8  8  0  8  0  0]
    np.array([ 8, 0, 8, 8, 8, 8, 8, 10, 0, 8, 8, 8, 8, 0, 8, 0, 0]) action 2 player -1 [ 1  2  0 13  2 13  0 10  5 13  0 14  4  1 14  6  1]

- player 1 nembak - clear
    np.array([1, 0, 0, 0, 0, 0, 0, 0, 7, 7, 7, 7, 7, 7, 7, 0, 0]) action 0: nembak [0 0 0 0 0 0 0 8 7 7 7 7 7 0 7 0 0]
    np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) action 0: g nembak [0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1]
    np.array([9, 7, 7, 7, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) action 0: g nemabk [0 8 8 8 8 8 8 1 1 1 0 0 0 0 0 0 0]

- player -1 nembak - clear
    np.array([7, 7, 7, 7, 7, 7, 7, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]) action 0: nembak [7 7 7 7 7 0 7 0 0 0 0 0 0 0 0 8 0]
    np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]) action 0: g nembk [0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 1]
    np.array([0, 0, 0, 0, 0, 0, 0, 0, 9, 7, 7, 7, 7, 7, 7, 0, 0]) action 0: g nemabk [1 1 0 0 0 0 0 0 0 8 8 8 8 8 8 1 0]

- player 1 skip home player -1 - clear
    np.array([0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) action 6: home skipped [0 0 0 0 0 0 0 3 1 1 1 1 1 1 0 0 0]

- player -1 skip home player 1 - clear
    np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0]) action 6: home skipped [1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 3 0]

- player 1 skip their turn - clear
    np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 1]) action 7: turn skipped [0 0 0 0 0 0 0 0 0 0 0 0 0 0 9 0 0]

- player -1 skip their turn - clear
    np.array([0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]) action 7: turn skipped [0 0 0 0 0 0 9 0 0 0 0 0 0 0 0 0 0]

- edge cases - clear
    np.array([0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]) action 7: player 1 skipped their turn, but player -1 dont have a valid move, so skip status stays on [0 0 0 0 0 0 9 0 0 0 0 0 0 0 0 0 1]
    np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 1]) action 7: player -1 skipped their turn, but player 1 dont have a valid move, so skip status stays on [0 0 0 0 0 0 0 0 0 0 0 0 0 0 9 0 1]
    np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0]) action 0: player 1 nembak player -1, player -1 dont have a valid move, skip status activated [ 0  0  1  0  0  0  0 10  0  0  0  0  0  0  0  0  1]
    np.array([0, 0, 0, 0, 0, 9, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]) action 0: player -1 nembak player 1, player 1 dont have a valid move, skip status activated [ 0  0  0  0  0  0  0  0  0  0  1  0  0  0  0 10  1]

tes value and terminated
- not over - clear
    np.array([ 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 90, 0]) player 1: True
    np.array([ 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 90, 0]) player -1: True
    np.array([ 1, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 90, 0]) player 1: False
    np.array([ 1, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 90, 0]) player -1: False
    np.array([ 0, 0, 0, 0, 0, 0, 0, 7, 1, 0, 0, 0, 0, 0, 0, 90, 0]) player 1: False
    np.array([ 0, 0, 0, 0, 0, 0, 0, 7, 1, 0, 0, 0, 0, 0, 0, 90, 0]) player -1: False

- value - clear
    np.array([ 0, 0, 0, 0, 0, 0, 0, 90, 0, 0, 0, 0, 0, 0, 0, 7, 0]) player 1: 1
    np.array([ 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 90, 0]) player 1: -1
    np.array([ 0, 0, 0, 0, 0, 0, 0, 49, 0, 0, 0, 0, 0, 0, 0, 49, 0]) player 1: 0
    np.array([ 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 90, 0]) player -1: 1
    np.array([ 0, 0, 0, 0, 0, 0, 0, 90, 0, 0, 0, 0, 0, 0, 0, 7, 0]) player -1: -1
    np.array([ 0, 0, 0, 0, 0, 0, 0, 49, 0, 0, 0, 0, 0, 0, 0, 49, 0]) player -1: 0

tes valid moves - clear
- np.array([7, 7, 7, 7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7, 0, 0]) player 1 non skip [1. 1. 1. 1. 1. 1. 1. 0.]
- np.array([0, 7, 7, 7, 0, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 0, 0]) player 1 non skip [0. 1. 1. 1. 0. 1. 0. 0.]
- np.array([7, 7, 7, 7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7, 0, 1]) player 1 skip [0. 0. 0. 0. 0. 0. 0. 1.]
- np.array([0, 7, 7, 7, 0, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7, 0, 1]) player 1 skip [0. 0. 0. 0. 0. 0. 0. 1.]

tes change prespective - clear
- np.array([8, 8, 8, 8, 8, 8, 8, 8, 2, 2, 2, 2, 2, 2, 2, 2, 1]) player 1 non flip [8 8 8 8 8 8 8 8 2 2 2 2 2 2 2 2 1]
- np.array([8, 8, 8, 8, 8, 8, 8, 8, 2, 2, 2, 2, 2, 2, 2, 2, 1]) player -1 flip [2 2 2 2 2 2 2 2 8 8 8 8 8 8 8 8 1]

"""