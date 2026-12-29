# code for which player ID won, 0 or 1
PLAYER1_WIN = 0
PLAYER2_WIN = 1

# code for tie and not finished
TIE = -1
GAME_NOT_OVER = -2


class Board:
    """Board for a TicTacToe Game.

    This tracks the position and identity of marks on the game board
    and allows checking for a winner.

    Example of usage:

    import random
    board = Board()

    # random legal moves - for example purposes
    def choose_move(board_obj: Board) -> int:
        legal_moves = [i for i, mark in enumerate(board_obj.cells) if mark == 0]
        return random.choice(legal_moves)

    player = 0
    while True:
        move = choose_move(board)
        board.play_turn(player, move)
        status = board.game_status()
        if status != TTT_GAME_NOT_OVER:
            if status in [TTT_PLAYER1_WIN, TTT_PLAYER2_WIN]:
                print(f"player {status} won")
            else:  # status == TTT_TIE
                print("Tie Game")
            break
        player = player ^ 1  # swaps between players 0 and 1
    """

    def __init__(self):
        # self.cells stores how many shells a cell contains
        # self.cells is a 1D array length 16
        # cells idx 0 to 6 are player 1's (ID 0) territory, home is idx 7
        # cells idx 9 to 15 are player 2's (ID 1) territory, home is idx 8
        self.cells = [7, 7, 7, 7, 7, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7]

        # if an agent landed on their home, the next agent's move is skipped
        self.skip = False
                      
    def reset(self):
        """Reset all cells and skip value"""
        self.cells = [7, 7, 7, 7, 7, 7, 7, 0, 0, 7, 7, 7, 7, 7, 7, 7]
        self.skip = False

    def play_turn(self, agent, pos):
        """Start moving shells from the cell chosen by agent.

        The following are required for a move to be valid:
        * The agent must be a known agent ID (either 0 or 1).
        * cannot skip if there is a valid move on their territory
        * The cell must have at least 1 shell.
        * The cell must be in their territory and cannot move shells from their home

        If any of those are not true, an assertion will fail.
        """

        assert agent in [0, 1], "Invalid agent"

        # only assert this IF their action is to skip their turn
        if pos == 16:   
            # if the sum of shells in their territory > 0 (meaning there is still a valid move to be made) OR self.skip is true, then agent cannot skip
            assert sum(self.cells[0:7]) == 0 or self.skip if agent == 0 else sum(self.cells[9:16]) == 0 or self.skip, "Cant skip, still have a valid move"
        
        # only assert these IF action is to NOT skip their turn
        else:           
            assert self.skip == False, "Its your turn to skip"
            assert self.cells[pos] >= 1, "cell is empty"
            assert pos in [0, 1, 2, 3, 4, 5, 6] if agent == 0 else pos in [9, 10, 11, 12, 13, 14, 15], "Invalid move location"


        if pos == 16:       # action to skip their turn
            self.skip = False   # set skip to False bcs turn has now been skipped
        else:               # normal action
            next_idx = pos + 1

            """does not affect player 1, no need to check if agent == 0"""
            if next_idx == 16:      # special case for player 2: if next idx is 16 (oob)
                next_idx = 8        # tp to our home 

            if agent == 0:             # if the one playing is player 1
                while True:
                    shells_left = self.cells[next_idx - 1]      # grab the shells 
                    self.cells[next_idx - 1] = 0             # remove shells from cell we just grabbed 
                    for i in range(shells_left):
                        if next_idx == 8:                # if next idx is player 2's home
                            next_idx = 9                   # skip to idx 9
                        if next_idx == 16:              # if next idx is 16 (oob)
                            next_idx = 0                    # wrap back to idx 0
                        self.cells[next_idx] += 1          # deposit one shell
                        next_idx += 1       # increment next_idx so its always pointing towards the next cell

                    if next_idx == 8:       # if landed on our home
                        self.skip = True        # next agent's turn will be skipped
                        break   # end turn

                    if self.cells[next_idx - 1] == 1:        # if the last cell we already deposited a shell into (the cell we landed on) is empty (now 1)
                        if next_idx - 1 in [0, 1, 2, 3, 4, 5, 6] and self.cells[15 - (next_idx - 1)] > 0:       # if landed on our territory AND there are shells from enemy territory
                            total_shells = self.cells[next_idx - 1] + self.cells[15 - (next_idx - 1)]     # combine shells from enemy territory
                            self.cells[7] += total_shells      # add total_shells to our home
                            self.cells[next_idx - 1] = 0            # set both cells to 0
                            self.cells[15 - (next_idx - 1)] = 0
                        
                        # if landed on our territory, after that we end turn 
                        # if landed on enemy territory we do nothing, end turn
                        break   
                    
                    # if the last cell we already deposited a shell into (the cell we landed on) is NOT empty we continue

            else:             # if the one playing is player 2
                while True:
                    if next_idx == 8:
                        shells_left = self.cells[15]      # grab the shells 
                        self.cells[15] = 0             # remove shells from cell we just grabbed 
                    else:  
                        shells_left = self.cells[next_idx - 1]      # grab the shells 
                        self.cells[next_idx - 1] = 0             # remove shells from cell we just grabbed 

                    for i in range(shells_left):
                        if next_idx == 7:                # if next idx is player 1's home
                            next_idx = 9                   # skip it, go straight to idx 9
                        if next_idx == 16:              # special case for player 2: if next idx is 16 (oob)
                            next_idx = 8                    # tp to our home 
                        self.cells[next_idx] += 1          # deposit one shell

                        if next_idx == 8:               
                            next_idx = 0        # in this special case, after tp to our home, tp back to idx 0
                        else:
                            next_idx += 1       # increment next_idx so its always pointing towards the next cell

                    if next_idx == 0:       # if landed on our home
                        self.skip = True        # next agent's turn will be skipped
                        break   # end turn

                    if self.cells[next_idx - 1] == 1:        # if the last cell we already deposited a shell into (the cell we landed on) is empty (now 1)
                        if next_idx - 1 in [9, 10, 11, 12, 13, 14, 15] and self.cells[15 - (next_idx - 1)] > 0:       # if landed on our territory AND there are shells from enemy territory
                            total_shells = self.cells[next_idx - 1] + self.cells[15 - (next_idx - 1)]     # combine shells from enemy territory
                            self.cells[8] += total_shells      # add total_shells to our home
                            self.cells[next_idx - 1] = 0            # set both cells to 0
                            self.cells[15 - (next_idx - 1)] = 0
                        
                        # if landed on our territory, after that we end turn 
                        # if landed on enemy territory we do nothing, end turn
                        break       
                        
                    
                    # if the last cell we already deposited a shell into (the cell we landed on) is NOT empty we continue

    def game_status(self):
        """Return status (winner, TIE if no winner, or GAME_NOT_OVER)."""
        # if there are still shells in both players territory not including their homes, the game is not over
        if sum(self.cells[0:7] + self.cells[9:16]) != 0:
            return GAME_NOT_OVER
        
        # there are no shells left in both players territory not including their homes, decide who the winner is
        if self.cells[7] > self.cells[8]:
            return PLAYER1_WIN
        if self.cells[8] > self.cells[7]:
            return PLAYER2_WIN
        if self.cells[7] == self.cells[8]:
            return TIE
        

    def __str__(self):
        # Split the array into two halves
        # Example: if cells are [10, 20, 30, 40, 50, 60, 70, 80]
        mid = len(self.ids) // 2
        top_half = self.ids[mid:]  # then top half is [50, 60, 70, 80]
        bottom_half_reversed = self.ids[:mid][::-1]  # then bottom half is [40, 30, 20, 10]
        
        # Convert to strings and join with spaces
        line1 = ' '.join(map(str, top_half))
        line2 = ' '.join(map(str, bottom_half_reversed))
        
        # Result:
        # 50 60 70 80
        # 40 30 20 10
        return f"{line1}\n{line2}"

    def legal_moves(self, agent):
        """Returns a list of legal moves
           (indices for cells that are in their territory, that are not empty, and not their home)."""
        
        if self.skip:
            return [16]

        if agent == 0:
            legal_idxes = [0, 1, 2, 3, 4, 5, 6]
        elif agent == 1:
            legal_idxes = [9, 10, 11, 12, 13, 14, 15]

        legal_idxes = [legal_idx for legal_idx in legal_idxes if self.cells[legal_idx] > 0]

        # if legal_idxes is empty meaning no shells can be moved, return idx 16 to skip their turn
        return [16] if len(legal_idxes) == 0 else legal_idxes