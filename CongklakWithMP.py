import numpy as np 
import torch
import torch.nn.functional as F
from multiprocessing import Queue, Process
import random
import os
import time
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from CalculateELO import calculateELO1, calculateELO2
from Congklak import Congklak
from Network import ResNet
from MCTS import MCTSParallel

import debugpy

# Tell debugpy to attach to child processes
debugpy.configure({"subProcess": True})

torch.manual_seed(0)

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

class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None
        self.game_length = 1

class AlphaZeroParallel:
    def __init__(self, network, optimizer, args):
        self.network = network
        self.network.eval()

        self.optimizer = optimizer 
        self.args = args

    def learn(self):
        # setup writer jangan di __init__ krn kalo pake mp objecknya harus di pickle, writer gbs di pickle, jadinya error
        str = f"{self.args['run_name']}_gamesPerIter={self.args['num_total_games']}_parallel_games={self.args['num_parallel_games']}_cpu={self.args['num_cpu_cores']}_num_simulation={self.args['num_searches']}_epoch={self.args['num_epochs']}_lr=0.001_cpuct={self.args['cpuct']}_temp={self.args['temperature']}_dir_alpha={self.args['dirichlet_alpha']}_dir_eps={self.args['dirichlet_epsilon']}_batch_size={self.args['batch_size']}"
        writerFileName = get_unique_filename(f"runs", str)
        writer = SummaryWriter(writerFileName)
        
        prevModelElo = 0

        for iteration in trange(self.args['num_iterations']):
            game = Congklak(7, -999)   # instance ini cuma buat manggil method didalem class Congklak sama MP, JANGAN PAKE BUAT YG LAIN
            mcts = MCTSParallel(game, self.args, self.network)

            all_policy_losses = []
            all_value_losses = []
            all_losses = []
            all_entropies = []
            all_network_values = []
            all_game_lengths = []
            all_game_results = np.array([0, 0, 0])

            # Path to load weights in each process
            if iteration == 0:
                network_path = None
            else:
                network_path = f"model_weights\{self.args['run_name']}\Iter{iteration - 1}.pt"

            processes = []
            queue = Queue()
            for worker_id in range(self.args['num_cpu_cores']):
                p = Process(target=self.self_play_worker, args=(network_path, game.__class__, mcts, queue))
                processes.append(p)
                p.start()

            # Collect memory from all workers
            all_memory = []
            for _ in processes:
                memory, game_lengths, game_results = queue.get()

                all_memory.extend(memory)
                all_game_lengths.extend(game_lengths)
                all_game_results = all_game_results + game_results

            for p in processes:
                p.join()

            # Train on the aggregated memory (on main GPU)
            self.network.train()
            for epoch in range(self.args['num_epochs']):
                policy_losses, value_losses, losses, entropies, network_values = self.train(all_memory)

                all_policy_losses.append(policy_losses)
                all_value_losses.append(value_losses)
                all_losses.append(losses)
                all_entropies.append(entropies)
                all_network_values.append(network_values)


            torch.save(self.network.state_dict(), f"model_weights\{self.args['run_name']}\Iter{iteration}.pt")
            torch.save(self.optimizer.state_dict(), f"optimizer_weights\{self.args['run_name']}\Iter{iteration}.pt")

            # calculate current model elo
            self.network.eval()

            if iteration == 0:
                elo, res2 = calculateELO1(self.network, game, self.args)
                startFirstThenWinCount = res2[0]
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                prevModelPath = f"model_weights\{self.args['run_name']}\Iter{iteration - 1}.pt"

                prevModel = ResNet(9, 128, device)
                prevModel.load_state_dict(torch.load(prevModelPath, map_location=device))
                prevModel.eval()

                elo, res2 = calculateELO2(prevModel, prevModelElo, self.network, game, self.args)
                startFirstThenWinCount = res2[0]

            prevModelElo = elo

            # logging
            writer.add_scalar('Loss/Avg_Policy', np.mean(all_policy_losses), iteration)
            writer.add_scalar('Loss/Avg_Value', np.mean(all_value_losses), iteration)
            writer.add_scalar('Loss/Avg_Total_Loss', np.mean(all_losses), iteration)
            writer.add_scalar('Networks/Avg_Entropy', np.mean(all_entropies), iteration)
            writer.add_histogram('Networks/Value_Predictions', np.asarray(all_network_values), iteration)
            writer.add_scalar('Selfplay/Avg_Game_Length', np.mean(all_game_lengths), iteration)

            writer.add_scalar('Performance/Elo', elo, iteration)
            startFirstThenWinPercent = startFirstThenWinCount / self.args["num_parallel_games_for_elo"] * 100
            writer.add_scalar('Performance/Start_First_Then_Win%', startFirstThenWinPercent, iteration)
        
            all_game_results = all_game_results / np.sum(all_game_results) * 100        
            writer.add_scalar('Selfplay/Player_1_Win%', all_game_results[PLAYER_1_WIN_INDEX], iteration)
            writer.add_scalar('Selfplay/Player_-1_Win%', all_game_results[PLAYER_NEG_1_WIN_INDEX], iteration)
            writer.add_scalar('Selfplay/Draw%', all_game_results[DRAW_INDEX], iteration)

        # make sure writer finishes logging before script ends (important)
        writer.flush()
        writer.close()
        time.sleep(1)

    def self_play_worker(self, network_path, game_class, mcts, queue):
        # Recreate game and network on this worker's GPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        game = game_class(7, 7)   # instance ini cuma buat manggil method didalem class Congklak sama MP, JANGAN PAKE BUAT YG LAIN
        
        network = ResNet(9, 128, device)
        if network_path != None:
            network.load_state_dict(torch.load(network_path, map_location=device))
        network.eval()
        optimizer = None   # not needed for self‑play

        alphaZero = AlphaZeroParallel(network, optimizer, self.args)

        memory = []
        game_lengths = []
        game_results = np.array([0, 0, 0])
        
        return_memory, return_game_lengths, return_game_results = alphaZero.selfPlay(game, mcts)
            
        memory.extend(return_memory)
        game_lengths.extend(return_game_lengths)
        game_results = game_results + return_game_results

        queue.put([memory, game_lengths, game_results])
        
    def selfPlay(self, game, mcts):
        return_memory = []
        return_game_lengths = []
        return_game_results = np.array([0, 0, 0])

        player = 1 if np.random.random() < 0.5 else -1      # 50-50 chance of starting with player 1 or -1

        spGames = []
        shellCountArr = [7,8,9]
        for spg in range(self.args['num_parallel_games']):
            shellCount = shellCountArr.pop()
            shellCountArr.append(shellCount)
            spGames.append(SPG(Congklak(7, shellCount)))

        while len(spGames) > 0:
            states = np.stack([spg.state for spg in spGames])
            neutral_states = game.change_perspective(states, player)

            mcts.search(neutral_states, spGames, useNoise=True)
            
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                
                action_probs = np.zeros(game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                spg.memory.append((spg.root.state, action_probs, player))
                
                # untuk setiap game step sebelom temp_treshold, action probsnya dikasih temperature untuk exploration. 
                # diatas treshold, actionnya dipilih secara greedy
                if spg.game_length <= self.args['temp_treshold']:
                    temperature_action_probs = action_probs ** (1 / self.args['temperature'])
                    temperature_action_probs /= np.sum(temperature_action_probs) # Divide temperature_action_probs with its sum in case of an error
                    action = np.random.choice(game.action_size, p=temperature_action_probs)
                else:
                    action = np.argmax(action_probs)

                spg.state = game.get_next_state(spg.state, action, player)
                spg.game_length += 1

                value, is_terminal = game.get_value_and_terminated(spg.state, player)

                if is_terminal:
                    for hist_neutral_state, hist_action_probs, hist_player in spg.memory:
                        hist_outcome = value if hist_player == player else game.get_opponent_value(value)
                        return_memory.append((
                            game.get_encoded_state(hist_neutral_state),
                            hist_action_probs,
                            hist_outcome
                        ))
                    
                    """unsure if this is correct"""
                    if value == 0:      # if game results in a draw
                        return_game_results[DRAW_INDEX] += 1
                    elif value == 1:    # if game results in a win
                        if player == 1:
                            return_game_results[PLAYER_1_WIN_INDEX] += 1
                        elif player == -1:
                            return_game_results[PLAYER_NEG_1_WIN_INDEX] += 1

                    return_game_lengths.append(spg.game_length)

                    del spGames[i]
                    
            player = game.get_opponent(player)
            
        return return_memory, return_game_lengths, return_game_results
                
    def train(self, memory):
        policy_losses = []
        value_losses = []
        losses = []
        entropies = []
        network_values = []

        random.shuffle(memory)

        for batchIdx in range(0, len(memory), self.args['batch_size']):
            sample = memory[batchIdx:min(len(memory) - 1, batchIdx + self.args['batch_size'])] # Change to memory[batchIdx:batchIdx+self.args['batch_size']] in case of an error
            
            if len(sample) < self.args['batch_size']:
                continue

            states, policy_targets, value_targets = zip(*sample)
            states, policy_targets, value_targets = np.array(states), np.array(policy_targets), np.array(value_targets).reshape(-1, 1)
            
            states = torch.tensor(states, dtype=torch.float32, device=self.network.device)
            policy_targets = torch.tensor(policy_targets, dtype=torch.float32, device=self.network.device)
            value_targets = torch.tensor(value_targets, dtype=torch.float32, device=self.network.device)
            
            out_policies, out_values = self.network(states)
            
            policy_loss = F.cross_entropy(out_policies, policy_targets)
            value_loss = F.mse_loss(out_values, value_targets)
            loss = policy_loss + value_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Everything below is for logging
            with torch.no_grad():
                probs = F.softmax(out_policies, dim=1)
                entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean().item()

            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            losses.append(loss.item())
            entropies.append(entropy)

            #bikin out_values jadi standard python list dulu
            out_values = out_values.detach().cpu().flatten().tolist()
            network_values.append(out_values)  

        return policy_losses, value_losses, losses, entropies, network_values


if __name__ == '__main__':
    args = {
        'run_name': "NewBaselineVariable",
        'num_searches': 600,        # 600
        'num_iterations': 100,        # 8 
        'num_total_games': 500, # 500
        'num_parallel_games': 125,  # 125
        'num_parallel_games_for_elo': 100,   # 100
        'num_cpu_cores': 4, #4
        'num_epochs': 4,
        'batch_size': 128, #128
        'cpuct': 2,   # 2
        'temp_treshold': 10,    # 10
        'temperature': 1.25,    # 1.25
        'dirichlet_epsilon': 0.25,
        'dirichlet_alpha': 0.3    # 0.3   
    }
    
    os.makedirs(f"model_weights/{args['run_name']}", exist_ok=False)
    os.makedirs(f"optimizer_weights/{args['run_name']}", exist_ok=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using: {device}")

    network = ResNet(9, 128, device)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001, weight_decay=0.0001)

    alphaZero = AlphaZeroParallel(network, optimizer, args)
    alphaZero.learn()


"""

tensorboard --logdir=runs
http://localhost:6006/


Notes:

Congklak Veriable:
implementasinya awalnya mau holdCount sama shellCount bs ganti2 tapi krn kodenya g pernah didesain untuk itu jadinya implementasinya susah. 
Sebenernya bs aja jalanin tapi bakal lama runtimenya sama hasilnya jg g terlalu bagus keknya.
Masalahnya mcts expect panjang statenya sama, g mungkin bs klo holeCountnya diubah
Bisa jg di pad panjang statenya trs di untuk policy logitsnya di truncate, tapi klo di truncate nanti ada informasi yg ilang dong, error policynya bs tinggi

Jadi sekarang settle untuk ngubah shellCount aja antara 7/8/9. 
6 entah knp bikin hang. Harusnya si g error ya g ketemu bugnya dmn
mungkin performance model variable bs improve klo tambahin informasi shellCount nya di encoded state, mungkin perlu tambahin variable shellCount di spGames ato apa gt biar bs kebawa ke mctsnya

apa proof bahwa dia play perfect?
apakah krn dia mulai duluan lalu menang cukup?



- cara biar bs debug di mp: 1)pip install debugpy==1.5.1 2)download debugpy version 1.5.1 di extensions vsc 3)set debugpy.configure({"subProcess": True}) 4)harus atur launch.json mungkin
- congklak cuma perlu satu instance aja, bs di reuse dmn aja. tapi biar bagus di bbrp tempat dibuat instance baru
- mcts juga sama, asal networknya sama bisa di reuse dmn aja

- contoh neutral state 
[l1p1, l2p1, ..., l7p1, hp1, l1p-1, l2p-1, ..., l7p-1, hp-1, s]


- contoh state dr prespektif player 1 
[l1p1, l2p1, ..., l7p1, hp1, l1p-1, l2p-1, ..., l7p-1, hp-1, s]


- contoh state dr prespektif player -1 
[l1p-1, l2p-1, ..., l7p-1, hp-1, l1p1, l2p1, ..., l7p1, hp1, s]

                        l = lobang
                        p1 = player 1
                        p-1 = player -1
                        s = skip
                        h = home

- get_value_and_terminated() argument action diganti player. inputnya tetep sama 
- biar gampang, get next state() selalu expect state dari prespective player 1. Kalo argumen playernya -1, di change prespective di awal dan sebelom return

- for more accurate elos, increase num_parallel_games_for_elo
- state is not properly represented for nn
- added 50-50 chance of starting with player 1 or -1
- skip index gbs diganti jadi variable di class Congklak krn networknya harus blajar kalo ad angka 1 di skip index actionnya harus 7 (skip).
- sebelom muzero, review cat flow. cat flow mungkin udh g valid lagi krn beberapa kode udh di ganti.
- added temperature_action_probs /= np.sum(temperature_action_probs) to prevent ValueError: probabilities do not sum to 1
- Biasanya game2 yg udh solved berakhir dalam draw selama agentnya play optimally. tapi untuk congklak jarang draw krn susah untuk draw. draw kan harus 49-49, kebanyakan game berakhir dengan poin selain itu.
  optimal di congklak adalah siapapun yg menang duluan menang.
- Tiap iterasi, game congklak di re-instance dengan jumlah holes dan shells yg beda. instance game itu di pass kmn2, jadi semua state sama policy untuk training menyesuaikan ukurannya sama game. Untuk 1 iterasi, panjang arraynya sama, untuk iterasi selanjutnya bs beda.
  untuk bisa support variable holes sama shells, codebase di refactor dikit, trs pas mau di pass ke network harus di pad dulu. 
  encoding dibuat kyk begitu biar arti value di suatu index konsisten. Misal dari iter 1/2/3: index skip selalu konsisten di paling akhir, index ourTerritory selalu sama, etc. Biar networknya g bingung 
  
  

todo:
- cb nanti compare elo growth dari berbagai macam shell sama hole count.
- setiap projek harus bikin venv baru dengan semua importsnya jadi bikin penuh storage. solution?
- implementasi sekarang spawn 1 network di masing2 process which is innefficient. AKan lebi baik jk pake 1 network untuk semua processes tapi kompleks pake ray ato torch.multiprocessing
- run on linux to see how much faster
- hyperparam opt
- buat biar bs non alternating moves biar kalo harus skip player, g perlu ganti turn ke player nya
- kode brantakan cb bagusin
- tambahin method untuk continue training
- elo calculations cb di jadiin multicore


INSTALL
venv 3.6.8
CUDA 11.3.r11.3/compiler.29920130_0

pip install numpy 
pip install tensorboard
pip install torch==1.10.2+cu113 torchvision==0.11.2+cu113 torchaudio==0.10.2+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install tqdm
pip install debugpy==1.5.1
"""