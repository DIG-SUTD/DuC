
"""Attack mechanisms for decentralized random-walk learning."""

import random

from torch import nn


def init_mal(G, num_mal, zeta=1.0):
    """Initialize malicious nodes in the network.

    Parameters
    ----------
    G : networkx.Graph
        Communication graph.
    num_mal : int
        Number of malicious nodes.
    zeta : float, optional
        Probability that a malicious node eats an
        arriving walker. Default is 1.0.
    """

    if not 0 <= num_mal <= len(G):
        raise ValueError(
            "Invalid number of malicious nodes."
        )

    if not 0 <= zeta <= 1:
        raise ValueError(
            "Attack probability must be between 0 and 1."
        )

    # Initialize all nodes as non-malicious.
    for i in G:
        G.nodes[i]["mal"] = False
        G.nodes[i]["zeta"] = 0.0

    # Randomly select malicious nodes.
    mal_nodes = random.sample(
        list(G),
        k=num_mal
    )

    for i in mal_nodes:
        G.nodes[i]["mal"] = True
        G.nodes[i]["zeta"] = zeta

    G.graph["mal_nodes"] = mal_nodes


def mal_exec(
    G,
    RWs,
    t,
    mal_action="eat",
    global_dataloader=None
):
    """Execute attacks against visiting walkers.

    Parameters
    ----------
    G : networkx.Graph
        Communication graph.
    RWs : list
        List of active walkers.
    t : int
        Current time step.
    mal_action : str, optional
        Attack type: 'none', 'eat', or 'poison'.
    global_dataloader : DataLoader, optional
        Global dataset for loss tracking in
        synthetic experiments.
    """

    if mal_action not in ("none", "eat", "poison"):
        raise ValueError("Unknown attack type.")

    if mal_action == "none":
        return

    deleted_RWs = set()

    for RW in RWs:

        i = RW.current

        if not G.nodes[i]["mal"]:
            continue

        if mal_action == "eat":

            if random.random() < G.nodes[i]["zeta"]:

                deleted_RWs.add(RW)

        elif mal_action == "poison":

            if isinstance(RW.model, nn.Module):

                RW.poison()

            else:

                RW.poison(G)

                if global_dataloader is not None:

                    RW.update_loss(global_dataloader)

            RW.update_node_cache(G, t)

    # Remove walkers eliminated by malicious nodes.
    RWs[:] = [
        RW for RW in RWs
        if RW not in deleted_RWs
    ]
