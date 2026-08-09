"""
D-chain environment constructors.
Author: Nhat Nguyen (School of Computer Science - University of Adelaide)

"""


import numpy as np


class DChain():
    """
    A multi-agent version of the D-chain problem.

    ## Description
    The game starts with all agents at the top of a **m-ary** tree with depth **D**. Taking the branch **0** at each depth will bring the agent to the next node. 

    Agents traverse the tree until they reach a leaf node.

    ## Action Space
    The action shpae is `(1,)` in the range `{0, m}` indicating which branch at the node to traverse.

    ## Starting State
    The episode starts with the agents in state `[0]` (location [0, 0]).

    ## Rewards

    Reward schedule for a single agent:
    - Choose branch 0 at depth D: 1
    - Choose branch 0 at other depth: 0
    - Choose any other branch at depth level **d**: (D-d)/D

    ## Episode End
    The episode ends if the agent reaches a leaf node.

    ## Arguments

    ```python
    from envs.dchain import DChain
    Dchain(depth:int, branch:int)
    ```

    - `depth:int`: Used to specify the depth of the tree.
    - `branch:int`: Used to specify the number of branch per depth.

    """
    def __init__(self, depth:int, branch:int) -> None:
        self.max_depth = depth
        self.action_space = branch
        self.desc = np.zeros([branch, depth])
        self.desc[0][0] = 1
        for i in range(depth):
            for j in range(branch-1):
                self.desc[j+1][i] = (depth-i-1)/depth
        self.max_reward = np.sum(self.desc)

    def get_optimal(self, n:int) -> float:
        '''Return the utility of the joint optimal policies

        Args:
            n: number of components

        Returns:
            Utility of the optimal policies
        '''
        # Flatten to 1D
        flattened_array = self.desc.flatten()

        # Partially sort the flattened array so that the n largest elements are at the end
        partitioned_array = np.partition(flattened_array, -n)

        # Get the n largest elements
        return sum(partitioned_array[-n:])

