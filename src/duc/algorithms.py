
"""Duplication and creation mechanisms for random-walk learning."""

import random


def DIL(G, RWs, alg_params, t):
    """Duplicate walkers based on node inter-visit times."""

    forked_RWs = []
    prev_nodes = set()

    A = alg_params["A"]
    q = alg_params["q"]

    alg_init_t = alg_params.get("alg_init_t", 0)
    exec_nodes = alg_params.get("exec_nodes", "all")

    k = "0"

    for RW in RWs:

        k_full = RW.ID
        i = RW.current
        L_ik = G.nodes[i]["L_ik"]

        if i in prev_nodes:
            continue

        prev_nodes.add(i)

        if t >= alg_init_t and (
            exec_nodes == "all" or i in exec_nodes
        ):

            if t - L_ik[k] > A:

                if random.random() < q:

                    forked_ID = k_full + " " + str(t)

                    forked_RWs.append(
                        RW.fork(forked_ID)
                    )

            L_ik[k] = t

    RWs.extend(forked_RWs)


def CIL(G, RWs, alg_params, t):
    """Create walkers from locally cached models."""

    A2 = alg_params["A2"]
    q2 = alg_params["q2"]

    alg_init_t = alg_params.get("alg_init_t", 0)
    exec_nodes = alg_params.get("exec_nodes", "all")

    k = "0"

    for RW in RWs:

        i = RW.current
        L_ik = G.nodes[i]["L_ik"]
        L_ik[k] = t

    for i in G:

        if t >= alg_init_t and (
            exec_nodes == "all" or i in exec_nodes
        ):

            L_ik = G.nodes[i]["L_ik"]
            cached_RW = G.nodes[i]["RW_cache"]

            if (
                t - L_ik[k] > A2
                and cached_RW is not None
                and random.random() < q2
            ):

                created_ID = cached_RW.ID + " " + str(t)

                RWs.append(
                    cached_RW.fork(created_ID)
                )

                L_ik[k] = t


def DuC(G, RWs, alg_params, t):
    """Combine walker duplication and creation."""

    DIL(G, RWs, alg_params, t)
    CIL(G, RWs, alg_params, t)

