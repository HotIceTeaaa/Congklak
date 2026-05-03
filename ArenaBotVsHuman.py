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
    
class ResNet(nn.Module):
    def __init__(self, game, num_resBlocks, num_hidden, device):
        super().__init__()
        self.device = device

        # Initial projection
        self.startBlock = nn.Sequential(
            nn.Linear(17, num_hidden),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU()
        )
        
        self.backBone = nn.ModuleList(
            [ResBlock(num_hidden) for i in range(num_resBlocks)]
        )
        
        self.policyHead = nn.Sequential(
            nn.Linear(num_hidden, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, game.action_size)
        )

        self.valueHead = nn.Sequential(
            nn.Linear(num_hidden, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Tanh()
        )
        self.to(device)
        
    def forward(self, x):
        x = self.startBlock(x)
        for resBlock in self.backBone:
            x = resBlock(x)
        policy = self.policyHead(x)
        value = self.valueHead(x)
        return policy, value
        
        
class ResBlock(nn.Module):
    def __init__(self, num_hidden):
        super().__init__()
        self.fc1 = nn.Linear(num_hidden, num_hidden)
        self.bn1 = nn.BatchNorm1d(num_hidden)
        self.fc2 = nn.Linear(num_hidden, num_hidden)
        self.bn2 = nn.BatchNorm1d(num_hidden)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.bn2(self.fc2(x))
        x += residual
        x = F.relu(x)
        return x
        
class Node:
    def __init__(self, game, args, state, parent=None, action_taken=None, prior=0, visit_count=0):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior = prior
        
        self.children = []
        
        self.visit_count = visit_count
        self.value_sum = 0
        
    def is_fully_expanded(self):
        return len(self.children) > 0
    
    def select(self):
        best_child = None
        best_ucb = -np.inf
        
        for child in self.children:
            ucb = self.get_ucb(child)
            if ucb > best_ucb:
                best_child = child
                best_ucb = ucb
                
        return best_child
    
    def get_ucb(self, child):
        if child.visit_count == 0:
            q_value = 0
        else:
            q_value = 1 - ((child.value_sum / child.visit_count) + 1) / 2
        return q_value + self.args['cpuct'] * (math.sqrt(self.visit_count) / (child.visit_count + 1)) * child.prior
    
    def expand(self, policy):
        for action, prob in enumerate(policy):
            if prob > 0:
                child_state = self.state.copy()
                child_state = self.game.get_next_state(child_state, action, 1)
                child_state = self.game.change_perspective(child_state, player=-1)

                child = Node(self.game, self.args, child_state, self, action, prob)
                self.children.append(child)
                
        return child
            
    def backpropagate(self, value):
        self.value_sum += value
        self.visit_count += 1
        
        value = self.game.get_opponent_value(value)
        if self.parent is not None:
            self.parent.backpropagate(value)  

class MCTS:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
        
    @torch.no_grad()
    def search(self, state):
        root = Node(self.game, self.args, state, visit_count=1)
        
        policy, _ = self.model(
            torch.tensor(self.game.get_encoded_state(state), device=self.model.device).unsqueeze(0)
        )
        policy = torch.softmax(policy, axis=1).squeeze(0).cpu().numpy()
        
        valid_moves = self.game.get_valid_moves(state)
        policy *= valid_moves
        policy /= np.sum(policy)
        root.expand(policy)
        
        for search in range(self.args['num_searches']):
            node = root
            
            while node.is_fully_expanded():
                node = node.select()
                
            value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken)
            value = self.game.get_opponent_value(value)
            
            if not is_terminal:
                policy, value = self.model(
                    torch.tensor(self.game.get_encoded_state(node.state), device=self.model.device).unsqueeze(0)
                )
                policy = torch.softmax(policy, axis=1).squeeze(0).cpu().numpy()
                valid_moves = self.game.get_valid_moves(node.state)
                policy *= valid_moves
                policy /= np.sum(policy)
                
                value = value.item()
                
                node.expand(policy)
                
            node.backpropagate(value)    
            
            
        action_probs = np.zeros(self.game.action_size)
        for child in root.children:
            action_probs[child.action_taken] = child.visit_count
        action_probs /= np.sum(action_probs)
        return action_probs
    
class ArenaAgent:
    def __init__(self, model, game, args):
        self.model = model
        self.game = game
        self.args = args
        self.mcts = MCTS(self.game, self.args, self.model)

    def run(self, state):      
        policy = self.mcts.search(state)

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
    'network_weights': "saved_weights/model_AlphaZero_Congklak_5050Player1Neg1_Iter10.pt",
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

            

