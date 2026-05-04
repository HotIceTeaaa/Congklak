import torch

from Congklak import Congklak
    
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
            elif value == 0:
                res[1] += 1

            break

        player = game.get_opponent(player)


print(res)

            

