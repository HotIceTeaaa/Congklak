import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

from tqdm import trange

import random
import math

SKIP_INDEX = 16
SKIP_ACTION = 7
ENEMY_HOME_IDX = 15
OUR_HOME_IDX = 7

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

                    return state   
                else:                           # if the last cell we already deposited a shell into (the cell we landed on) is NOT empty we continue picking up shells 
                    continue
                    
    def get_valid_moves(self, state):
        valids = np.zeros(self.action_size)
        
        if state[SKIP_INDEX] == 1:
            valids[SKIP_ACTION] = 1
        else:
            for i in range(self.action_size - 1):
                if state[i] > 0: 
                    valids[i] = 1
        return valids
    
    def check_win(self, state):    
        return state[OUR_HOME_IDX] > state[ENEMY_HOME_IDX]
    
    def is_over(self, state):
        our_sum = np.sum(state[0:7])
        their_sum = np.sum(state[8:15])

        return our_sum + their_sum == 0
    
    def get_value_and_terminated(self, state, action):
        if self.is_over(state):
            if self.check_win(state):
                return 1, True
            else:
                return 0, True
        
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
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
    
    def get_encoded_state(self, state):
        return state.astype(np.float32)
    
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
        return q_value + self.args['C'] * (math.sqrt(self.visit_count) / (child.visit_count + 1)) * child.prior
    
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

class MCTSParallel:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
        
    @torch.no_grad()
    def search(self, states, spGames):
        policy, _ = self.model(
            torch.tensor(self.game.get_encoded_state(states), device=self.model.device)
        )
        policy = torch.softmax(policy, axis=1).cpu().numpy()
        policy = (1 - self.args['dirichlet_epsilon']) * policy + self.args['dirichlet_epsilon'] \
            * np.random.dirichlet([self.args['dirichlet_alpha']] * self.game.action_size, size=policy.shape[0])
        
        for i, spg in enumerate(spGames):
            spg_policy = policy[i]
            valid_moves = self.game.get_valid_moves(states[i])
            spg_policy *= valid_moves
            spg_policy /= np.sum(spg_policy)

            spg.root = Node(self.game, self.args, states[i], visit_count=1)
            spg.root.expand(spg_policy)
        
        for search in range(self.args['num_searches']):
            for spg in spGames:
                spg.node = None
                node = spg.root

                while node.is_fully_expanded():
                    node = node.select()

                value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken)
                value = self.game.get_opponent_value(value)
                
                if is_terminal:
                    node.backpropagate(value)
                    
                else:
                    spg.node = node
                    
            expandable_spGames = [mappingIdx for mappingIdx in range(len(spGames)) if spGames[mappingIdx].node is not None]
                    
            if len(expandable_spGames) > 0:
                states = np.stack([spGames[mappingIdx].node.state for mappingIdx in expandable_spGames])
                
                policy, value = self.model(
                    torch.tensor(self.game.get_encoded_state(states), device=self.model.device)
                )
                policy = torch.softmax(policy, axis=1).cpu().numpy()
                value = value.cpu().numpy()
                
            for i, mappingIdx in enumerate(expandable_spGames):
                node = spGames[mappingIdx].node
                spg_policy, spg_value = policy[i], value[i]
                
                valid_moves = self.game.get_valid_moves(node.state)
                spg_policy *= valid_moves
                spg_policy /= np.sum(spg_policy)

                node.expand(spg_policy)
                node.backpropagate(spg_value)

class AlphaZeroParallel:
    def __init__(self, model, optimizer, game, args):
        self.model = model
        self.optimizer = optimizer
        self.game = game
        self.args = args
        self.mcts = MCTSParallel(game, args, model)
        
    def selfPlay(self):
        return_memory = []
        player = 1
        spGames = [SPG(self.game) for spg in range(self.args['num_parallel_games'])]
        
        while len(spGames) > 0:
            states = np.stack([spg.state for spg in spGames])
            neutral_states = self.game.change_perspective(states, player)
            
            self.mcts.search(neutral_states, spGames)
            
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                neural_state = neutral_states[i]
                
                action_probs = np.zeros(self.game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                spg.memory.append((spg.root.state, action_probs, player))

                temperature_action_probs = action_probs ** (1 / self.args['temperature'])
                temperature_action_probs /= np.sum(temperature_action_probs)
                action = np.random.choice(self.game.action_size, p=temperature_action_probs) # Divide temperature_action_probs with its sum in case of an error

                spg.state = self.game.get_next_state(neural_state, action, player)

                value, is_terminal = self.game.get_value_and_terminated(spg.state, action)

                if is_terminal:
                    for hist_neutral_state, hist_action_probs, hist_player in spg.memory:
                        hist_outcome = value if hist_player == player else self.game.get_opponent_value(value)
                        return_memory.append((
                            self.game.get_encoded_state(hist_neutral_state),
                            hist_action_probs,
                            hist_outcome
                        ))
                    del spGames[i]
                    
            player = self.game.get_opponent(player)
            
        return return_memory
                
    def train(self, memory):
        random.shuffle(memory)
        for batchIdx in range(0, len(memory), self.args['batch_size']):
            sample = memory[batchIdx:min(len(memory) - 1, batchIdx + self.args['batch_size'])] # Change to memory[batchIdx:batchIdx+self.args['batch_size']] in case of an error
            state, policy_targets, value_targets = zip(*sample)
            
            state, policy_targets, value_targets = np.array(state), np.array(policy_targets), np.array(value_targets).reshape(-1, 1)
            
            state = torch.tensor(state, dtype=torch.float32, device=self.model.device)
            policy_targets = torch.tensor(policy_targets, dtype=torch.float32, device=self.model.device)
            value_targets = torch.tensor(value_targets, dtype=torch.float32, device=self.model.device)
            
            out_policy, out_value = self.model(state)
            
            policy_loss = F.cross_entropy(out_policy, policy_targets)
            value_loss = F.mse_loss(out_value, value_targets)
            loss = policy_loss + value_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
    
    def learn(self):
        for iteration in range(self.args['num_iterations']):
            memory = []
            
            self.model.eval()
            for selfPlay_iteration in trange(self.args['num_selfPlay_iterations'] // self.args['num_parallel_games']):
                memory += self.selfPlay()
                
            self.model.train()
            for epoch in trange(self.args['num_epochs']):
                self.train(memory)
            
            torch.save(self.model.state_dict(), f"model_{iteration}_{self.game}.pt")
            torch.save(self.optimizer.state_dict(), f"optimizer_{iteration}_{self.game}.pt")
            
class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None

game = Congklak()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ResNet(game, 9, 128, device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

args = {
    'C': 2,
    'num_searches': 10,        # 600
    'num_iterations': 8,        # 8 
    'num_selfPlay_iterations': 2, # 500
    'num_parallel_games': 2,  # 500
    'num_epochs': 4,
    'batch_size': 128, #128
    'temperature': 1.25,
    'dirichlet_epsilon': 0.25,
    'dirichlet_alpha': 0.3
}

alphaZero = AlphaZeroParallel(model, optimizer, game, args)
alphaZero.learn()
