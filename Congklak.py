import numpy as np 

# dengan asumsi jumlah maksimal hole di conklak cuma 9
MAX_INPUT_SIZE = 21
PAD_VALUE = -1
ENCODED_OUR_TERRITORY_START_IDX = 0
ENCODED_OUR_HOME_IDX = 9
ENCODED_THEIR_TERRITORY_START_IDX = 10
ENCODED_THEIR_HOME_IDX = 19
ENCODED_SKIP_IDX = 20

class Congklak:
    def __init__(self, holeCount, seedCount):
        self.holeCount = holeCount         # jumlah lubang di satu sisi
        self.seedCount = seedCount

        self.action_size = holeCount + 1    # +1 krn perlu skip action
        self.skipAction = holeCount

        self.ourTeritory = [i for i in range(holeCount)]        # territory ini tanpa homenya
        self.theirTeritory = [holeCount + 1 + i for i in range(holeCount)]      # territory ini tanpa homenya

        self.skipIndex = 2 * (holeCount + 1)
        self.ourHomeIndex = holeCount
        self.theirHomeIndex = 2 * holeCount + 1

        self.minuend = 2 * holeCount

        self.drawAmount = self.seedCount * self.holeCount
        self.winTreshold = self.drawAmount + 1

        self.rollAmount = holeCount + 1
        
    def get_initial_state(self):
        list = [self.seedCount for _ in range(self.holeCount)] + [0] + [self.seedCount for _ in range(self.holeCount)] + [0, 0]
        return np.array(list)
    
    def get_next_state(self, state, action, player):
        """
        state is the board based on the current players prespective

        assertations should not error if valid moves are implemented correctly
        """
        
        # flip the board so everything is based on player == 1 prespective
        if player == -1:
            state = self.change_perspective(state, player=-1)

        skip_status = bool(state[self.skipIndex])
        # IF their action is to skip their turn
        if action == self.skipAction:   
            # if the sum of shells > 0 OR skip status in state is False, then player cannot skip
            our_sum = np.sum(state[self.ourTeritory])
            assert our_sum == 0 or skip_status, f"Cant skip, still have a valid move {state}"

            # edge case: if enemy doesnt have shells to move
            their_sum = np.sum(state[self.theirTeritory])
            if their_sum == 0:
                state[self.skipIndex] = 1   # skip index stays 1, meaning the enemy (next to move) will be skipped
            else:
                state[self.skipIndex] = 0   # current player has been skipped, skip index set to 0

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

                    if board_idx == self.theirHomeIndex:               
                        board_idx += 1     
                    if board_idx == self.skipIndex:              # if next idx is the skip index (oob)
                        board_idx = 0                    # wrap back to idx 0

                    state[board_idx] += 1          # deposit one shell
                    
                if board_idx == self.ourHomeIndex:       
                    state[self.skipIndex] = 1        # next player's turn will be skipped

                    # flip the board again to return to its original prespective before returning
                    if player == -1:
                        state = self.change_perspective(state, player=-1)

                    return state

                if state[board_idx] == 1:        # if the last cell we already deposited a shell into (the cell we landed on) is empty (now 1)
                    if board_idx in self.ourTeritory and state[self.minuend - board_idx] > 0:       # if landed on our territory AND there are shells from enemy territory
                        total_shells = state[board_idx] + state[self.minuend - board_idx]    
                        state[self.ourHomeIndex] += total_shells     
                        state[board_idx] = 0           
                        state[self.minuend - board_idx] = 0

                    # if landed on our territory but shells from enemy territory is empty, we end turn 
                    # if landed on enemy territory we do nothing, end turn

                    # edge case: if enemy doesnt have shells to move
                    their_sum = np.sum(state[self.theirTeritory])
                    if their_sum == 0:
                        state[self.skipIndex] = 1   # set skip index to 1, meaning the enemy (next to move) will be skipped

                    # flip the board again to return to its original prespective before returning
                    if player == -1:
                        state = self.change_perspective(state, player=-1)
                        
                    return state  

                # if the last cell we already deposited a shell into (the cell we landed on) is NOT empty we continue picking up shells  
                else:                           
                    continue
                    
    def get_valid_moves(self, state):
        valids = np.zeros(self.action_size)
        
        if state[self.skipIndex] == 1:
            valids[self.skipAction] = 1
        else:
            # self.action_size - 1 because skip action already accounted for
            for i in range(self.action_size - 1):
                if state[i] > 0: 
                    valids[i] = 1

        return valids
    
    def check_win(self, state, player):    
        if player == 1:
            return state[self.ourHomeIndex] >= self.winTreshold
        
        return state[self.theirHomeIndex] >= self.winTreshold
    
    def check_draw(self, state):
        return state[self.ourHomeIndex] == state[self.theirHomeIndex] and state[self.ourHomeIndex] == self.drawAmount
    
    def get_value_and_terminated(self, state, player):
        if self.check_win(state, player):
            return 1, True
        if self.check_draw(state):
            return 0, True
        
        return 0, False
    
    def get_opponent(self, player):
        return -player
    
    def get_opponent_value(self, value):
        return -value
    
    def change_perspective(self, state, player):
        if player == -1:
            # sometimes the state are sent in batches (for data parallelism) sometimes its not
            if len(state.shape) == 1:
                skip = np.array([state[self.skipIndex]])
                new_state = state[:self.skipIndex]
                new_state = np.roll(new_state, self.rollAmount)
                new_state = np.append(new_state, skip)
            else:
                skip = state[:, -1:]     
                new_state = state[:, :-1]          
                new_state = np.roll(new_state, self.rollAmount, axis=1)
                new_state = np.concatenate((new_state, skip), axis=1)

            return new_state
        
        else:
            return state    # unchanged if player == 1
    
    def get_encoded_state(self, state):
        if len(state.shape) == 1:
            toNetwork = np.full(MAX_INPUT_SIZE, PAD_VALUE, dtype=np.float32)
            toNetwork[ENCODED_OUR_TERRITORY_START_IDX:ENCODED_OUR_TERRITORY_START_IDX + self.holeCount] = state[self.ourTeritory]
            toNetwork[ENCODED_OUR_HOME_IDX] = state[self.ourHomeIndex]
            toNetwork[ENCODED_THEIR_TERRITORY_START_IDX:ENCODED_THEIR_TERRITORY_START_IDX + self.holeCount] = state[self.theirTeritory]
            toNetwork[ENCODED_THEIR_HOME_IDX] = state[self.theirHomeIndex]
            toNetwork[ENCODED_SKIP_IDX] = state[self.skipIndex]
        else:
            batch_size = state.shape[0]
            toNetwork = np.full((batch_size, MAX_INPUT_SIZE), PAD_VALUE, dtype=np.float32)
            toNetwork[:, ENCODED_OUR_TERRITORY_START_IDX:ENCODED_OUR_TERRITORY_START_IDX + self.holeCount] = state[:, self.ourTeritory]
            toNetwork[:, ENCODED_OUR_HOME_IDX] = state[:, self.ourHomeIndex]
            toNetwork[:, ENCODED_THEIR_TERRITORY_START_IDX:ENCODED_THEIR_TERRITORY_START_IDX + self.holeCount] = state[:, self.theirTeritory]
            toNetwork[:, ENCODED_THEIR_HOME_IDX] = state[:, self.theirHomeIndex]
            toNetwork[:, ENCODED_SKIP_IDX] = state[:, self.skipIndex]

        return toNetwork
    
    def toTerminal(self, state):
        ourTerritory = state[0:self.ourHomeIndex]
        ourHome = state[self.ourHomeIndex]
        theirTerritory = state[self.holeCount + 1:self.theirHomeIndex]
        theirHome = state[self.theirHomeIndex]
        skipIndicator = state[self.skipIndex]
        
        ourTerritory = ourTerritory[::-1]
        ourTerritory = '    '.join(str(x) for x in ourTerritory)
        ourHome = str(ourHome)
        theirTerritory = '    '.join(str(x) for x in theirTerritory)
        theirHome = str(theirHome)
        skipIndicator = str(skipIndicator)
        indexHelper = '    '.join([str(x) for x in self.holeCount][::-1])

        print(f"{theirTerritory:^40}")
        print(f"{ourHome:<20}{theirHome:>20}")
        print(f"{ourTerritory:^40}")
        print(f"{indexHelper:^40}")
        print()
        print(f"{skipIndicator:^40}")
