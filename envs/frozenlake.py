"""
Frozen lake environment constructors.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)
References: https://gymnasium.farama.org/environments/toy_text/frozen_lake.

"""


from typing import List, Optional
from copy import deepcopy
import numpy as np
import time


MAX_TIME = 60   # Max map generation time.


class MaxTimeException(Exception):
    '''Raise when map generation time expires.'''
    pass


def is_valid(board: List[List[str]], max_row: int, max_col:int, goals: List[List[int]]) -> bool:
    """DFS to check if there's a valid path to any goal and remove the found goal

    Args:
        board: the grid
        max_row: number of rows
        max_col: number of columns
        goal: list of goal states

    Returns:
        True if there is a path to any goal
    """
    frontier, discovered = [], set()
    frontier.append((0, 0))
    while frontier:
        r, c = frontier.pop()
        if not (r, c) in discovered:
            discovered.add((r, c))
            directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]
            for x, y in directions:
                r_new = r + x
                c_new = c + y
                if r_new < 0 or r_new >= max_row or c_new < 0 or c_new >= max_col:
                    continue
                if [r_new, c_new] in goals:
                    goals.remove([r_new, c_new])
                    return True
                if board[r_new][c_new] != b'H':
                    frontier.append((r_new, c_new))
    return False


def check_board(board: List[List[str]], max_row: int, max_col:int, goals: List[List[int]]) -> bool:
    """Check if there is a valid path to all goals (a path is valid if it does not cross over any other goal)

    Args:
        board: the grid
        max_row: number of rows
        max_col: number of columns
        goals: list of goal states

    Returns:
        True if board is valid
    """
    converted_board = np.asarray(board, dtype='c')
    valid = False
    while True:
        init_goals = deepcopy(goals)
        valid = is_valid(converted_board, max_row, max_col, goals)
        if valid:
            if not goals:
                return True
            checked_goal = [goal for goal in init_goals if goal not in goals][0]
            converted_board[checked_goal[0]][checked_goal[1]] =  b'H'
        else:
            return False


def generate_random_map(size: List[int] = [4, 4], n_goals: int = 1, p: float = 0.8, seed: Optional[int] = None) -> List[str]:
    """Generates a random valid map (one that has valid paths from start to all goals)

    Args:
        size: size of each side of the grid
        n_goals: number of goal states
        p: probability that a tile is frozen
        seed: optional seed to ensure the generation of reproducible maps

    Returns:
        A random valid map
    """
    valid = False
    board = []  # initialize to make pyright happy
    max_row = size[0]
    max_col = size[1]

    np_random = np.random.default_rng(seed)

    start_time = time.time()
    while not valid:
        p = min(1, p)
        board = np_random.choice(["F", "H"], (max_row, max_col), p=[p, 1 - p])
        board[0][0] = "S"
        board[-1][-1] = "G"
        goals = [[max_row-1, max_col-1]]    # always have 1 goal state at the other end
        for _ in range(n_goals-1):
            if np.random.rand() > 0.5:
                pos = np.random.randint(low=0, high=max_col-1)
                board[max_row-1][pos] = "G"
                goals.append([max_row-1, pos])
            else:
                pos = np.random.randint(low=0, high=max_row-1)
                board[pos][max_col-1] = "G"
                goals.append([pos, max_col-1])
        # Check if board is valid.
        test_board = deepcopy(board)
        goals = sorted(goals)
        valid = check_board(test_board, max_row, max_col, goals)
        if not valid:
            if time.time() - start_time > MAX_TIME:
                raise MaxTimeException

    return ["".join(x) for x in board]


class FrozenLake():
    """
    A multi-agent version of the Frozen Lake game.
    Frozen lake involves crossing a frozen lake from start to goal without falling into any holes by walking over the frozen lake.

    ## Description
    The game starts with all agents at location [0,0] of the frozen lake grid world with the goals located at far extent of the world.

    Holes in the ice are distributed in set locations when using a pre-determined map or in random locations when a random map is generated.

    The agents make moves until they reach the goal or fall in a hole.

    Randomly generated worlds will always have a path to the goal.

    ## Action Space
    The action shape is `(1,)` in the range `{0, 3}` indicating which direction to move the players.

    - 0: Move up
    - 1: Move down
    - 2: Move left
    - 3: Move right

    ## Starting State
    The episode starts with the agents in state `[0]` (location [0, 0]).

    ## Rewards

    Reward schedule for a single agent:
    - Reach goal after t steps: 0.99^t
    - Reach hole: 0
    - Reach frozen: 0

    ## Episode End
    The episode ends if the following happens:
        1. The agent moves into a hole.
        2. The agent reaches the goal.

    ## Arguments

    ```python
    from envs.frozenlake import FrozenLake
    FrozenLake(desc=None)
    ```

    `desc=None`: Used to specify maps non-preloaded maps.

    Exa,ple of a custom map.
    ```
        desc=["SFFF", "FHFH", "FFFH", "HFFG"].
    ```
    The tile letters denote:
    - "S" for Start tile
    - "G" for Goal tile
    - "F" for frozen tile
    - "H" for a tile with a hole

    A random generated map can be specified by calling the function `generate_random_map`.
    ```
    from envs.frozenlake import import generate_random_map

    FrozenLake(desc=generate_random_map(size=[8, 8]))
    ```

    If `desc=None` a random 4x4 map with 80% of locations frozen will be generated.
    """
    def __init__(self, desc:list=None):
        if desc is None:
            try:
                desc = generate_random_map()
            except MaxTimeException:
                print("Generation time expired.")
                raise
        self.desc = desc = np.asarray(desc, dtype="c")
        self.nrow, self.ncol = desc.shape
        self.goals = self.get_goals()
        self.traps = self.get_traps()
        self.action_space = list(range(4))

    def get_goals(self):
        '''Return the positions of goal states.'''
        x_coors, y_coors = np.where(self.desc == b'G')
        goals = list()
        for i in range(len(x_coors)):
            goals.append((x_coors[i], y_coors[i]))
        return goals

    def get_traps(self):
        '''Return the positions of holes.'''
        x_coors, y_coors = np.where(self.desc == b'H')
        traps = list()
        for i in range(len(x_coors)):
            traps.append((x_coors[i], y_coors[i]))
        return traps

    def move(self, position, action) -> tuple[int, int]:
        '''Movement of agent

        Args:
            position: starting position of agent
            action: action of agent

        Returns:
            End position of agent
        '''
        x, y = position
        if action == 0:  # up
            x = max(x - 1, 0)
        elif action == 1:  # down
            x = min(x + 1, self.nrow - 1)
        elif action == 2:  # left
            y = max(y - 1, 0)
        elif action == 3:  # right
            y = min(y + 1, self.ncol - 1)
        return (x, y)

    def check_done(self, position) -> tuple[bool, bool]:
        '''Check if agent has reached the goal or fell into a hole.
        
        Args:
            position: position of agent

        Returns:
            tuple: A tuple containing:
            - 'rewarded': True if agent reaches the goal
            - 'trapped': True if agent falls into a hole
        '''
        rewarded = False
        if position in self.goals:
            rewarded = True
        trapped = False
        if position in self.traps:
            trapped = True
        return rewarded, trapped

    def step(self, position, action) -> tuple[tuple[int, int], bool, bool]:
        '''Perform an action

        Args:
            position: starting position of agent
            action: action of agent

        Returns:
            tuple: A tuple containing:
            - 'new_position': new position of agent
            - 'rewarded': True if agent reaches the goal
            - 'trapped': True if agent falls into a hole
        '''
        new_position = self.move(position, action)
        rewarded, trapped = self.check_done(new_position)
        return new_position, rewarded, trapped

    def walk(self, position, action_sequence) -> tuple[tuple[int, int], float, bool]:
        '''Perform a sequence of actions
        
        Args:
            position: starting position of agent
            action_sequence: sequence of action of agent

        Returns:
            tuple: A tuple containing:
            - 'position': new position of agent
            - 'reward': received rewards
            - 'terminated': True if episode ends
        '''
        path_length = 0
        for action in action_sequence:
            position, rewarded, trapped = self.step(position, action)
            path_length += 1
            if trapped:
                return position, 0, True
            if rewarded:
                return position, np.power(0.99, path_length), True
        return position, 0, False

