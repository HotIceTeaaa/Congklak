# noqa: D212, D415
"""
# Tic Tac Toe

```{figure} classic_tictactoe.gif
:width: 140px
:name: tictactoe
```

This environment is part of the <a href='..'>classic environments</a>. Please read that page first for general information.

| Import             | `from pettingzoo.classic import tictactoe_v3` |
|--------------------|-----------------------------------------------|
| Actions            | Discrete                                      |
| Parallel API       | Yes                                           |
| Manual Control     | No                                            |
| Agents             | `agents= ['player_1', 'player_2']`            |
| Agents             | 2                                             |
| Action Shape       | (1)                                           |
| Action Values      | [0, 8]                                        |
| Observation Shape  | (3, 3, 2)                                     |
| Observation Values | [0,1]                                         |


Tic-tac-toe is a simple turn based strategy game where 2 players, X and O, take turns marking spaces on a 3 x 3 grid. The first player to place 3 of their marks in a horizontal, vertical, or diagonal line is the winner.

### Observation Space

The observation is a dictionary which contains an `'observation'` element which is the usual RL observation described below, and an  `'action_mask'` which holds the legal moves, described in the Legal Actions Mask section.

The main observation is 2 planes of the 3x3 board. For player_1, the first plane represents the placement of Xs, and the second plane shows the placement of Os. The possible values for each cell are 0 or 1; in the first plane, 1 indicates that an X has been placed in that cell, and 0 indicates
that X is not in that cell. Similarly, in the second plane, 1 indicates that an O has been placed in that cell, while 0 indicates that an O has not been placed. For player_2, the observation is the same, but Xs and Os swap positions, so Os are encoded in plane 1 and Xs in plane 2. This allows for
self-play.

#### Legal Actions Mask

The legal moves available to the current agent are found in the `action_mask` element of the dictionary observation. The `action_mask` is a binary vector where each index of the vector represents whether the action is legal or not. The `action_mask` will be all zeros for any agent except the one
whose turn it is. Taking an illegal move ends the game with a reward of -1 for the illegally moving agent and a reward of 0 for all other agents.

### Action Space

Each action from 0 to 8 represents placing either an X or O in the corresponding cell. The cells are indexed as follows:


 ```
0 | 3 | 6
_________

1 | 4 | 7
_________

2 | 5 | 8
 ```

### Rewards

| Winner | Loser |
| :----: | :---: |
| +1     | -1    |

If the game ends in a draw, both players will receive a reward of 0.

### Version History

* v3: Fixed bug in arbitrary calls to observe() (1.8.0)
* v2: Legal action mask in observation replaced illegal move list in infos (1.5.0)
* v1: Bumped version of all environments due to adoption of new agent iteration scheme where all agents are iterated over after they are done (1.4.0)
* v0: Initial versions release (1.0.0)

"""

# harusnya buat alpha zero untuk connect 4 dulu sih untuk confirm kode alpha zeronya jalan g, kalo iya nanti baru lanjut congklak biar debug gampang
# tes nanti apakah normalisasi shells di home dan shells di teritory mempertinggi hasil



from __future__ import annotations

import os

import gymnasium
import numpy as np
import pygame
from gymnasium import spaces
from gymnasium.utils import EzPickle

from pettingzoo import AECEnv
from Board_Congklak import GAME_NOT_OVER, TIE, Board
from idkWhatHappend import AgentSelector
from pettingzoo.utils import wrappers


def env(**kwargs):
    env = raw_env(**kwargs)
    env = wrappers.AssertOutOfBoundsWrapper(env)
    env = wrappers.OrderEnforcingWrapper(env)
    return env

class raw_env(AECEnv, EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "Congklak",
        "is_parallelizable": False,
        "render_fps": 5,
    }

    def __init__(self, render_mode = None, screen_width=1215, screen_length=400):
        super().__init__()
        EzPickle.__init__(self, render_mode, screen_width, screen_length)
        self.board = Board()

        self.agents = ["player_1", "player_2"]
        self.possible_agents = self.agents[:]

        self.action_spaces = {i: spaces.Discrete(8) for i in self.agents}
        self.observation_spaces = {
            i: spaces.Dict({
                "observation": spaces.Box(
                    low=0,
                    high=98,  # Max seeds in a cell
                    shape=(16,4),  # 4 channels for raw shell count, player 1 territory, player 2 territory, and skip channel
                    dtype=np.int8
                ),
                "action_mask": spaces.Box(
                    low=0, 
                    high=1,
                    shape=(8,),  # 7 possible actions (which holes are playable) + 1 skip action
                    dtype=np.int8
                )
            })
            for i in self.agents
        }

        self.rewards = {i: 0 for i in self.agents}
        self.terminations = {i: False for i in self.agents}
        self.truncations = {i: False for i in self.agents}
        self.infos = {i: {} for i in self.agents}

        self._agent_selector = AgentSelector(self.agents)
        self.agent_selection = self._agent_selector.reset()

        self.render_mode = render_mode
        self.screen_width = screen_width
        self.screen_length = screen_length
        self.screen = None

        if self.render_mode == "human":
            self.clock = pygame.time.Clock()

    def observe(self, agent):
        cur_player = self.possible_agents.index(agent)
        observation = np.empty((16, 4), dtype=np.int8)

        # Channel 0: Number of seeds in each hole (for all holes)
        """did not reverse the second half of the cell array"""
        observation[:, 0] = self.board.cells 

        # Channel 1: 1 if hole belongs to current player
        if cur_player == 0:     # if cur_player is player 1 (ID 0)
            observation[0:8, 1] = 1   # current player holes are idx 0-7 (including store)
            observation[8:16, 1] = 0
        else:                   # if cur_player is player 2 (ID 1)
            observation[8:16, 1] = 1  # current player holes are idx 8-15 (including store)
            observation[0:8, 1] = 0

        # Channel 2: 1 if hole belongs to opponent
        if cur_player == 0:     # if cur_player is player 1 (ID 0)
            observation[8:16, 2] = 1  # opponent holes are idx 8-15 (including store)
            observation[0:8, 2] = 0
        else:                   # if cur_player is player 2 (ID 1)
            observation[0:8, 2] = 1   # opponent holes are idx 0-7 (including store)
            observation[8:16, 2] = 0

        # Channel 3: 1 if the agent needs to skip their turn
        observation[:, 3] = [1 if self.board.skip else 0 for _ in range(16)]

        action_mask = self._get_mask(cur_player)

        return {"observation": observation, "action_mask": action_mask}

    def _get_mask(self, agent):
        action_mask = np.zeros(8, dtype=np.int8)

        # Per the documentation, the mask of any agent other than the currently selected one is all zeros.
        if agent == self.agents.index(self.agent_selection):
            for i in self.board.legal_moves(agent):
                if i == 16:                 # if board returns idx 16 that means the only legal move is to skip
                    action_mask[7] = 1
                    break
                else:
                    action_mask[i % 9] = 1  # modulo 9 to get the proper action idx, independent of which player is playing

        return action_mask

    """getters"""
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    # action in this case is a value from 0 to 7
    # 0-6 is action idx which cell to choose
    # 7 is action idx for skip
    """action is assumed to be valid"""
    def step(self, action):
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            return self._was_dead_step(action)

        # convert action to a range the board accepts
        # convert [0,7] to [0,16]
        if action == 7:             # skip action
            pos = 16                # skip pos
        elif self.agents.index(self.agent_selection) == 0:  # if cur_player ID is 0
            pos = action                                    # pos is a number from 0 to 6
        elif self.agents.index(self.agent_selection) == 1:  # if cur_player ID is 1
            pos = action + 9                                # pos is a number from 9 to 15

        self.board.play_turn(self.agents.index(self.agent_selection), pos)

        status = self.board.game_status()
        if status != GAME_NOT_OVER:
            if status == TIE:
                pass
            else:
                winner = status  # either PLAYER1_WIN or PLAYER2_WIN
                loser = winner ^ 1  # 0 -> 1; 1 -> 0
                self.rewards[self.agents[winner]] += 1
                self.rewards[self.agents[loser]] -= 1

            # once either play wins or there is a draw, game over, both players are done
            self.terminations = {i: True for i in self.agents}
            self._accumulate_rewards()

        self.agent_selection = self._agent_selector.next()

        if self.render_mode == "human":
            self.render()

    def reset(self, seed=None, options=None):
        self.board.reset()

        self.agents = self.possible_agents[:]
        self.rewards = {i: 0 for i in self.agents}
        self._cumulative_rewards = {i: 0 for i in self.agents}
        self.terminations = {i: False for i in self.agents}
        self.truncations = {i: False for i in self.agents}
        self.infos = {i: {} for i in self.agents}

        # selects the first agent
        self._agent_selector.reinit(self.agents)
        self.agent_selection = self._agent_selector.reset()

        if self.render_mode is not None and self.screen is None:
            pygame.init()

        if self.render_mode == "human":
            self.screen = pygame.display.set_mode(
                (self.screen_width, self.screen_length)
            )
            pygame.display.set_caption("Congklak")
        elif self.render_mode == "rgb_array":
            self.screen = pygame.Surface((self.screen_width, self.screen_length))

    def close(self):
        pass

    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn(
                "You are calling render method without specifying any render mode."
            )
            return

        screen_width = self.screen_width
        screen_length = self.screen_length

        # Load and blit the board image for the game
        board_img = pygame.image.load("congklakBoard.png").convert()
        board_img = pygame.transform.scale(
            board_img, (int(screen_width), int(screen_length))
        )

        self.screen.blit(board_img, (0, 0))

        font = pygame.font.Font(None, int(screen_length / 5))
        BLACK = (0,0,0)
        board_idx_to_coords = {
            0: (920, 215),
            1: (805, 215),
            2: (690, 215),
            3: (575, 215),
            4: (460, 215),
            5: (345, 215),
            6: (230, 215),
            7: (85, 165),
            8: (1050, 165),
            9: (230, 103),
            10: (345, 103),
            11: (460, 103),
            12: (575, 103),
            13: (690, 103),
            14: (805, 103),
            15: (920, 103),
        }

        for i in range(16):
            shell_count = str(self.board.cells[i])
            text = font.render(shell_count, True, BLACK)
            self.screen.blit(text, board_idx_to_coords[i])

        if self.render_mode == "human":
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])

        observation = np.array(pygame.surfarray.pixels3d(self.screen))

        return (
            np.transpose(observation, axes=(1, 0, 2))
            if self.render_mode == "rgb_array"
            else None
        )