# inference_server.py
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np
import torch
from queue import Empty

torch.set_num_threads(1)

# Adjust this import to match how you currently import ResNet
from Network import ResNet


class RemoteNetwork:
    """
    Worker-side proxy. Drop-in replacement for ResNet inside MCTSParallel.
    Workers send encoded states, block until the server replies.
    """
    def __init__(self, request_queue, response_queue):
        self.request_queue = request_queue
        self.response_queue = response_queue
        # Kept only so existing code that reads .device doesn't break
        self.device = torch.device("cpu")

    def __call__(self, encoded_states_np):
        # encoded_states_np: numpy array produced by game.get_encoded_state(states)
        self.request_queue.put(encoded_states_np)
        policy_np, value_np = self.response_queue.get()
        return policy_np, value_np


def inference_server(model_path, game_class, args,
                     request_queues, response_queues, stop_event):

    import sys
    print(f"[SERVER] entered, pid={os.getpid()}", flush=True)

    """
    Runs in its own process (started with 'spawn').
    Owns the only CUDA context used for self-play inference.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game = game_class()
    network = ResNet(game, 9, 128, device)
    network.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    network.eval()

    print(f"[SERVER] model loaded on {device}", flush=True)

    while not stop_event.is_set():
        batch = []          # list of (worker_id, numpy_states)
        got_one = False

        # Block until at least one worker asks for inference
        while not got_one and not stop_event.is_set():
            for i, rq in enumerate(request_queues):
                try:
                    states = rq.get(timeout=0.01)
                    batch.append((i, states))
                    got_one = True
                    break
                except Empty:
                    continue

        if stop_event.is_set():
            break

        # Brief grace window: pick up any other worker requests already queued
        deadline = time.perf_counter() + 0.0005
        while time.perf_counter() < deadline:
            got_more = False
            for i, rq in enumerate(request_queues):
                try:
                    batch.append((i, rq.get_nowait()))
                    got_more = True
                except Empty:
                    pass
            if not got_more:
                break

        # One forward pass for the whole batch
        all_np = np.concatenate([s for _, s in batch], axis=0)
        all_t = torch.tensor(all_np, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits, values = network(all_t)
            probs = torch.softmax(logits, dim=1)

        # Send results back, split per worker
        idx = 0
        for i, s in batch:
            n = s.shape[0]
            response_queues[i].put((
                probs[idx:idx + n].cpu().numpy(),
                values[idx:idx + n].cpu().numpy(),
            ))
            idx += n