import numpy as np 
import torch
import torch.nn.functional as F
import random
import os
import time
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from CalculateELO import calculateELO1, calculateELO2
from Congklak import Congklak
from Network import ResNet
from MCTS import MCTSParallel

import multiprocessing as mp
from multiprocessing import Queue, Process, Event
from inference_server import RemoteNetwork, inference_server

#import debugpy

# Tell debugpy to attach to child processes
#debugpy.configure({"subProcess": True})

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
    def __init__(self, network, optimizer, game, args):
        self.network = network
        self.optimizer = optimizer
        self.game = game
        self.args = args
        self.mcts = MCTSParallel(game, args, network)

    """
    def learn(self):
        # setup writer jangan di __init__ krn kalo pake mp objecknya harus di pickle, writer gbs di pickle, jadinya error
        str = f"{args['run_name']}_gamesPerIter={args['num_total_games']}_parallel_games={args['num_parallel_games']}_cpu={args['num_cpu_cores']}_num_simulation={args['num_searches']}_epoch={args['num_epochs']}_lr=0.001_cpuct={args['cpuct']}_temp={args['temperature']}_dir_alpha={args['dirichlet_alpha']}_dir_eps={args['dirichlet_epsilon']}_batch_size={args['batch_size']}"
        writerFileName = get_unique_filename(f"runs", str)
        writer = SummaryWriter(writerFileName)
        
        prevModelElo = 0

        for iteration in trange(self.args['num_iterations']):
            start = time.perf_counter()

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
                network_path = f"model_weights\{args['run_name']}\Iter{iteration - 1}.pt"

            processes = []
            queue = Queue()
            for worker_id in range(self.args['num_cpu_cores']):
                p = Process(target=self.self_play_worker, args=(network_path, self.game.__class__, self.args, queue))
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

            end = time.perf_counter()
            mins = (end - start) / 60

            # Save network checkpoint
            torch.save(self.network.state_dict(), f"model_weights\{args['run_name']}\Iter{iteration}.pt")
            torch.save(self.optimizer.state_dict(), f"optimizer_weights\{args['run_name']}\Iter{iteration}.pt")

            # calculate current model elo
            self.network.eval()

            if iteration == 0:
                elo, res2 = calculateELO1(self.network, self.args)
                startFirstThenWinCount = res2[0]
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                prevModelPath = f"model_weights\{args['run_name']}\Iter{iteration - 1}.pt"

                prevModel = ResNet(game, 9, 128, device)
                prevModel.load_state_dict(torch.load(prevModelPath, map_location=device))
                prevModel.eval()

                elo, res2 = calculateELO2(prevModel, prevModelElo, self.network, self.args)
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

    def self_play_worker(self, network_path, game_class, args, queue):
        # Recreate game and network on this worker's GPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        game = game_class()
        network = ResNet(game, 9, 128, device)
        if network_path != None:
            network.load_state_dict(torch.load(network_path, map_location=device))
        network.eval()

        optimizer = None   # not needed for self‑play
        alphaZero = AlphaZeroParallel(network, optimizer, game, args)

        memory = []
        game_lengths = []
        game_results = np.array([0, 0, 0])
        
        return_memory, return_game_lengths, return_game_results = alphaZero.selfPlay()
            
        memory.extend(return_memory)
        game_lengths.extend(return_game_lengths)
        game_results = game_results + return_game_results

        queue.put([memory, game_lengths, game_results])
    """
    
    def learn(self):
        str = f"{args['run_name']}_gamesPerIter={args['num_total_games']}_parallel_games={args['num_parallel_games']}_cpu={args['num_cpu_cores']}_num_simulation={args['num_searches']}_epoch={args['num_epochs']}_lr=0.001_cpuct={args['cpuct']}_temp={args['temperature']}_dir_alpha={args['dirichlet_alpha']}_dir_eps={args['dirichlet_epsilon']}_batch_size={args['batch_size']}"
        writerFileName = get_unique_filename(f"runs", str)
        writer = SummaryWriter(writerFileName)

        prevModelElo = 0

        for iteration in trange(self.args['num_iterations']):
            start = time.perf_counter()

            all_policy_losses = []
            all_value_losses = []
            all_losses = []
            all_entropies = []
            all_network_values = []
            all_game_lengths = []
            all_game_results = np.array([0, 0, 0])

            # ---------- CHANGED: save current weights for the server ----------
            run_name = args['run_name']
            current_path = f"model_weights/{run_name}/current.pt"
            torch.save(self.network.state_dict(), current_path)
            # ---------------------------------------------------------------

            # ---------- CHANGED: spawn inference server + workers ----------
            num_workers = self.args['num_cpu_cores']

            # One context for all shared IPC objects and the server.
            ctx = mp.get_context("spawn")

            request_queues  = [ctx.Queue() for _ in range(num_workers)]
            response_queues = [ctx.Queue() for _ in range(num_workers)]
            result_queue    = ctx.Queue()
            stop_event      = ctx.Event()

            server = ctx.Process(
                target=inference_server,
                args=(current_path, self.game.__class__, self.args,
                    request_queues, response_queues, stop_event),
            )
            server.start()

            # Workers can stay forked: they never touch CUDA and they inherit the queues via fork.
            processes = []
            for worker_id in range(num_workers):
                p = Process(
                    target=self.self_play_worker,
                    args=(worker_id,
                        request_queues[worker_id],
                        response_queues[worker_id],
                        self.game.__class__,
                        self.args,
                        result_queue),
                )
                processes.append(p)
                p.start()

            # Collect memory from all workers
            all_memory = []
            for _ in processes:
                memory, game_lengths, game_results = result_queue.get()
                all_memory.extend(memory)
                all_game_lengths.extend(game_lengths)
                all_game_results = all_game_results + game_results

            # Join workers first, then stop the server
            for p in processes:
                p.join()

            stop_event.set()
            server.join()
            # --------------------------------------------------------------

            # Train on the aggregated memory (on main GPU)
            self.network.train()
            for epoch in range(self.args['num_epochs']):
                policy_losses, value_losses, losses, entropies, network_values = self.train(all_memory)

                all_policy_losses.append(policy_losses)
                all_value_losses.append(value_losses)
                all_losses.append(losses)
                all_entropies.append(entropies)
                all_network_values.append(network_values)

            end = time.perf_counter()
            mins = (end - start) / 60

            # ---------- CHANGED: forward slashes in paths ----------
            torch.save(self.network.state_dict(),   f"model_weights/{run_name}/Iter{iteration}.pt")
            torch.save(self.optimizer.state_dict(), f"optimizer_weights/{run_name}/Iter{iteration}.pt")
            # -------------------------------------------------------

            self.network.eval()

            if iteration == 0:
                elo, res2 = calculateELO1(self.network, self.args)
                startFirstThenWinCount = res2[0]
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                # ---------- CHANGED: forward slashes ----------
                prevModelPath = f"model_weights/{run_name}/Iter{iteration - 1}.pt"
                # ---------------------------------------------

                prevModel = ResNet(game, 9, 128, device)
                prevModel.load_state_dict(torch.load(prevModelPath, map_location=device))
                prevModel.eval()

                elo, res2 = calculateELO2(prevModel, prevModelElo, self.network, self.args)
                startFirstThenWinCount = res2[0]

            prevModelElo = elo

            # logging (unchanged)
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

        writer.flush()
        writer.close()
        time.sleep(1)
        
    def self_play_worker(self, worker_id, request_queue, response_queue, game_class, args, result_queue):
        print(f"[WORKER {worker_id}] started, pid={os.getpid()}", flush=True)

        # Must be set before any torch call so this process stays CPU-only
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        import torch
        torch.set_num_threads(1)

        game = game_class()
        network = RemoteNetwork(request_queue, response_queue)
        alphaZero = AlphaZeroParallel(network, None, game, args)

        print(f"[WORKER {worker_id}] entering selfPlay", flush=True)

        memory, game_lengths, game_results = alphaZero.selfPlay()

        print(f"[WORKER {worker_id}] finished selfPlay", flush=True)
        result_queue.put([memory, game_lengths, game_results])

    def selfPlay(self):
        return_memory = []
        return_game_lengths = []
        return_game_results = np.array([0, 0, 0])

        player = 1 if np.random.random() < 0.5 else -1      # 50-50 chance of starting with player 1 or -1
        spGames = [SPG(self.game) for spg in range(self.args['num_parallel_games'])]
        
        while len(spGames) > 0:
            states = np.stack([spg.state for spg in spGames])
            neutral_states = self.game.change_perspective(states, player)
            
            self.mcts.search(neutral_states, spGames, useNoise=True)
            
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                
                action_probs = np.zeros(self.game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                spg.memory.append((spg.root.state, action_probs, player))

                temperature_action_probs = action_probs ** (1 / self.args['temperature'])
                temperature_action_probs /= np.sum(temperature_action_probs) # Divide temperature_action_probs with its sum in case of an error
                action = np.random.choice(self.game.action_size, p=temperature_action_probs)

                spg.state = self.game.get_next_state(spg.state, action, player)
                spg.game_length += 1

                value, is_terminal = self.game.get_value_and_terminated(spg.state, player)

                if is_terminal:
                    for hist_neutral_state, hist_action_probs, hist_player in spg.memory:
                        hist_outcome = value if hist_player == player else self.game.get_opponent_value(value)
                        return_memory.append((
                            self.game.get_encoded_state(hist_neutral_state),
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
                    
            player = self.game.get_opponent(player)
            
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
    game = Congklak()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using: {device}")
    network = ResNet(game, 9, 128, device)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001, weight_decay=0.0001)

    args = {
        'run_name': "FastBaselineLinux",
        'num_searches': 100,        # 600
        'num_iterations': 100,        # 8 
        'num_total_games': 20, # 500
        'num_parallel_games': 20,  # 125
        'num_parallel_games_for_elo': 10,   # 100
        'num_cpu_cores': 2, #4
        'num_epochs': 4,
        'batch_size': 128, #128
        'cpuct': 2,
        'temperature': 1.25,
        'dirichlet_epsilon': 0.25,
        'dirichlet_alpha': 0.3
    }

    os.makedirs(f"model_weights/{args['run_name']}", exist_ok=True)
    os.makedirs(f"optimizer_weights/{args['run_name']}", exist_ok=True)

    alphaZero = AlphaZeroParallel(network, optimizer, game, args)
    alphaZero.learn()


"""

tensorboard --logdir=runs
http://localhost:6006/

Notes:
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
- congklak without MP blom sama dengan congklak with MP
- state is not properly represented for nn
- added 50-50 chance of starting with player 1 or -1
- skip index gbs diganti jadi variable di class Congklak krn networknya harus blajar kalo ad angka 1 di skip index actionnya harus 7 (skip).
- sebelom muzero, review cat flow. cat flow mungkin udh g valid lagi krn beberapa kode udh di ganti.
- added temperature_action_probs /= np.sum(temperature_action_probs) to prevent ValueError: probabilities do not sum to 1
- Biasanya game2 yg udh solved berakhir dalam draw selama agentnya play optimally. tapi untuk congklak jarang draw krn susah untuk draw. draw kan harus 49-49, kebanyakan game berakhir dengan poin selain itu.
  optimal di congklak adalah siapapun yg menang duluan menang.

todo:
- cb nanti compare elo growth dari berbagai macam shell sama hole count.
- setiap projek harus bikin venv baru dengan semua importsnya jadi bikin penuh storage. solution?
- implementasi sekarang spawn 1 network di masing2 process which is innefficient. AKan lebi baik jk pake 1 network untuk semua processes tapi kompleks pake ray ato torch.multiprocessing
- run on linux to see how much faster
- hyperparam opt like cpuct and temp (also bikin first few steps pake temp, kemudian argmax)
- tes sim 50 doang ok g save time? Bs match the strength dengan waktu training yg lebih kurang/kurleb sama? 
- Harus buat biar bs non alternating moves biar kalo harus skip player, g perlu ganti turn ke player nya
- kode brantakan cb bagusin
- elo calculations cb di jadiin multicore


INSTALL
venv 3.10.14
source .venv/bin/activate

sudo apt update
sudo apt install nvidia-driver-595-open
sudo reboot

verify with:
nvidia-smi
outputnya:
NVIDIA-SMI 595.91.07              Driver Version: 595.91.07      CUDA Version: 13.2
sepertinya backwards compatible sama CUDA 12.4 sama run pytorch 2.4.0

pip install --upgrade pip
pip install numpy tensorboard tqdm debugpy
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
"""