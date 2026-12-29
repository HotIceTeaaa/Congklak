import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

from tqdm import trange
from multiprocessing import Queue, Process

import random
import math
import os

RIGHT = 0
BOT_RIGHT = 1
BOTTOM = 2
BOT_LEFT = 3

class TicTacToe:
    def __init__(self):
        self.row_count = 5
        self.column_count = 5
        self.required_length_for_point = 3
        self.player_1_points = 0
        self.player_neg_1_points = 0
        # 4 planes of size row_count x column_count stacked on top of each other
        # each plane represent a direction
        self.blocking_planes = np.zeros((4, self.row_count, self.column_count))  
        self.action_size = self.row_count * self.column_count
        
    def __repr__(self):
        return "TicTacToe"
        
    def get_initial_state(self):
        return np.zeros((self.row_count, self.column_count))
    
    def step(self, state, action, player):
        row = action // self.column_count
        column = action % self.column_count
        state[row, column] = player

        """
        4 directions we want to check:

        direction 0: check for point, required_length_for_point cell to the right
        direction 1: check for point, required_length_for_point cell to the bottom right diagonal 
        direction 2: check for point, required_length_for_point cell to the bottom
        direction 3: check for point, required_length_for_point cell to the bottom left diagonal
        """

        right = state[row, column:column+self.required_length_for_point]
        bot_right_diag = np.diag(state[row:, column:])[:self.required_length_for_point]
        bottom = state[row:row+self.required_length_for_point, column]
        bot_left_diag = np.diag(np.flip(state[row:, :column+1], axis=1))[:self.required_length_for_point]

        # must be this number to score a point
        total = player * self.required_length_for_point

        if np.sum(right) == total and self.is_free(row, column, RIGHT):
            self.block(row, column, RIGHT)
            self.add_points(player)

        if np.sum(bot_right_diag) == total and self.is_free(row, column, BOT_RIGHT):
            self.block(row, column, BOT_RIGHT)
            self.add_points(player)

        if np.sum(bottom) == total and self.is_free(row, column, BOTTOM):
            self.block(row, column, BOTTOM)
            self.add_points(player)

        if np.sum(bot_left_diag) == total and self.is_free(row, column, BOT_LEFT):
            self.block(row, column, BOT_LEFT)
            self.add_points(player)

        return state
    
    # make sures the each cell is not being blocked
    def is_free(self, row, col, direction):
        common = self.blocking_planes[RIGHT, row, col] == 0
        if direction == RIGHT:
            return common and self.blocking_planes[RIGHT, row, col + 1] == 0
        if direction == BOT_RIGHT:
            return common and self.blocking_planes[BOT_RIGHT, row + 1, col + 1] == 0
        if direction == BOTTOM:
            return common and self.blocking_planes[BOTTOM, row + 1, col] == 0
        if direction == BOT_LEFT:
            return common and self.blocking_planes[BOT_LEFT, row + 1, col - 1] == 0
    
    # prevents the cells in arr to be checked for points in the same direction again
    def block(self, row, col, direction):
        self.blocking_planes[direction, row, col] = 1
        
        if direction == RIGHT:
            self.blocking_planes[RIGHT, row, col + 1] = 1
        if direction == BOT_RIGHT:
            self.blocking_planes[BOT_RIGHT, row + 1, col + 1] = 1
        if direction == BOTTOM:
            self.blocking_planes[BOTTOM, row + 1, col] = 1
        if direction == BOT_LEFT:
            self.blocking_planes[BOT_LEFT, row + 1, col - 1] = 1
    
    def add_points(self, player):
        if player == 1:
            self.player_1_points += 1
        elif player == -1:
            self.player_neg_1_points += 1
    
    def get_valid_moves(self, state):
        return (state.reshape(-1) == 0).astype(np.uint8)
    
    def check_win(self, state, action):
        if action == None:
            return False
        
        row = action // self.column_count
        column = action % self.column_count
        player = state[row, column]

        if player == 1:
            return self.player_1_points > self.player_neg_1_points
        elif player == -1:
            return self.player_neg_1_points > self.player_1_points

    def get_value_and_terminated(self, state, action):
        if np.sum(self.get_valid_moves(state)) == 0:
            if self.check_win(state, action):
                return 1, True
            else:
                return 0, True
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        return state * player
    
    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        
        if len(state.shape) == 3:
            encoded_state = np.swapaxes(encoded_state, 0, 1)
        
        return encoded_state
    
class ResNet(nn.Module):
    def __init__(self, game, num_resBlocks, num_hidden, device):
        super().__init__()
        
        self.device = device
        self.startBlock = nn.Sequential(
            nn.Conv2d(3, num_hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_hidden),
            nn.ReLU()
        )
        
        self.backBone = nn.ModuleList(
            [ResBlock(num_hidden) for i in range(num_resBlocks)]
        )
        
        self.policyHead = nn.Sequential(
            nn.Conv2d(num_hidden, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * game.row_count * game.column_count, game.action_size)
        )
        
        self.valueHead = nn.Sequential(
            nn.Conv2d(num_hidden, 3, kernel_size=3, padding=1),
            nn.BatchNorm2d(3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3 * game.row_count * game.column_count, 1),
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
        self.conv1 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_hidden)
        self.conv2 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_hidden)
        
    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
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
                child_state = self.game.step(child_state, action, 1)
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

    def learn(self):
        for iteration in range(self.args['num_iterations']):
            import time
            start = time.time()
            # Save current model state to a temporary file
            model_path = f"temp_model_{iteration}.pt"
            torch.save(self.model.state_dict(), model_path)

            # Calculate how many self‑play games per worker
            total_games = self.args['num_selfPlay_iterations']
            games_per_worker = total_games // self.args['num_cpu_cores']
            # Ensure divisibility; you may adjust to handle remainder

            processes = []
            queue = Queue()
            for worker_id in range(self.args['num_cpu_cores']):
                p = Process(target=self.self_play_worker,
                            args=(model_path, self.game.__class__, self.args,
                                    worker_id, games_per_worker, queue))
                processes.append(p)
                p.start()

            # Collect memory from all workers
            all_memory = []
            for _ in processes:
                all_memory.extend(queue.get())

            for p in processes:
                p.join()

            # Clean up temporary file
            os.remove(model_path)

            # Train on the aggregated memory (on main GPU)
            self.model.train()
            for epoch in range(self.args['num_epochs']):
                self.train(all_memory)

            # Save model checkpoint
            torch.save(self.model.state_dict(), f"model_{iteration}_{self.game}.pt")
            end = time.time()
            print("Iter takes {:.2f}s".format(end - start))

    def self_play_worker(self, model_state_path, game_class, args, worker_id, num_games, queue):
        """
        Worker process: loads model from saved state, plays `num_games` self-play games,
        and puts the collected memory into the queue.
        """
        # Recreate game and model on this worker's GPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        game = game_class()   # e.g., ConnectFour()
        model = ResNet(game, 9, 128, device)
        model.load_state_dict(torch.load(model_state_path, map_location=device))
        model.eval()

        optimizer = None   # not needed for self‑play
        alphaZero = AlphaZeroParallel(model, optimizer, game, args)

        memory = []
        for _ in range(num_games // args['num_parallel_games']):
            memory.extend(alphaZero.selfPlay())   # each call plays args['num_parallel_games'] games in parallel

        queue.put(memory)
        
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
                
                action_probs = np.zeros(self.game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                spg.memory.append((spg.root.state, action_probs, player))

                temperature_action_probs = action_probs ** (1 / self.args['temperature'])
                temperature_action_probs /= np.sum(temperature_action_probs)
                action = np.random.choice(self.game.action_size, p=temperature_action_probs) # Divide temperature_action_probs with its sum in case of an error

                spg.state = self.game.step(spg.state, action, player)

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
        policy_losses = 0
        value_losses = 0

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

            policy_losses += policy_loss
            value_losses += value_loss

        print("Policy Loss: {:.2f} Value loss: {:.2f}".format(policy_losses, value_losses))
            
class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None

if __name__ == '__main__':
    game = TicTacToe()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ResNet(game, 9, 128, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

    args = {
        'C': 2,
        'num_searches': 600,        # 600
        'num_iterations': 8,        # 8 
        'num_selfPlay_iterations': 500, # 500
        'num_parallel_games': 125,  # 250
        'num_cpu_cores': 4, 
        'num_epochs': 4,
        'batch_size': 128,
        'temperature': 1.25,
        'dirichlet_epsilon': 0.25,
        'dirichlet_alpha': 0.3
    }

    alphaZero = AlphaZeroParallel(model, optimizer, game, args)
    alphaZero.learn()


"""
default config: 19,4GB RAM 4,8GB VRAM. takes ~22 mins for 1 iter
Sebelom di run: 10,2GB RAM 250MB VRAM
"""