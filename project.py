def gen_solution(durations: list[int], c: int, T: int) -> None | list[tuple]:
    # We'll implement a deterministic exact solver using shortest-path (Dijkstra)
    # over the state space. State: bitmask of chickens on the A side (1 means on A),
    # and boat side implied (boat starts on A). Boat side can be deduced from number
    # of trips taken parity, but easier: include boat side in state (0=A,1=B).
    # Transitions: choose a non-empty subset of up to c chickens from the boat side,
    # move them to the other side; cost is max duration among chosen chickens.
    # We'll compute shortest path from initial state (all on A, boat on A) to
    # goal state (none on A, boat on B). If shortest cost <= T, reconstruct
    # the sequence of departures with start times.

    from heapq import heappush, heappop

    N = len(durations)
    if N == 0:
        return []

    # Precompute subset lists per side
    # Represent positions as bitmask: bit i (0-based) = 1 if chicken i is on A
    all_on_A = (1 << N) - 1
    start_state = (all_on_A, 0)  # (mask, boat_side) boat_side 0=A,1=B
    goal_mask = 0

    # priority queue for Dijkstra: (cost, mask, boat_side)
    pq = []
    heappush(pq, (0, start_state[0], start_state[1]))
    dist = {start_state: 0}
    parent = {start_state: None}  # parent state and move
    move_info = {}  # state -> (chosen_list)

    # Precompute subsets grouped by mask and boat side for efficiency
    from itertools import combinations

    # helper: list of subsets (as tuple of indices) available when boat on side s for mask
    def subsets_for(mask, side):
        # if side==0, choose from A (bits 1); if side==1 choose from B (bits 0)
        candidates = []
        if side == 0:
            bits = mask
        else:
            bits = (~mask) & all_on_A
        idxs = [i for i in range(N) if (bits >> i) & 1]
        res = []
        # must choose at least one and at most c
        for k in range(1, min(c, len(idxs)) + 1):
            for comb in combinations(idxs, k):
                res.append(tuple(comb))
        return res

    # Dijkstra
    while pq:
        cost, mask, side = heappop(pq)
        state = (mask, side)
        if dist.get(state, float('inf')) < cost:
            continue
        if mask == goal_mask and side == 1:
            break
        # enumerate moves
        for comb in subsets_for(mask, side):
            # compute new mask and side
            if side == 0:
                # move from A to B: remove bits
                new_mask = mask
                for i in comb:
                    new_mask &= ~(1 << i)
            else:
                # move from B to A: add bits
                new_mask = mask
                for i in comb:
                    new_mask |= (1 << i)
            new_side = 1 - side
            duration = max(durations[i] for i in comb)
            new_cost = cost + duration
            new_state = (new_mask, new_side)
            if new_cost < dist.get(new_state, float('inf')):
                dist[new_state] = new_cost
                parent[new_state] = state
                move_info[new_state] = comb
                heappush(pq, (new_cost, new_mask, new_side))

    final_state = (goal_mask, 1)
    if final_state not in dist:
        return None
    if dist[final_state] > T:
        return None

    # reconstruct path from start to final_state
    path = []  # list of (comb, duration) in forward order
    s = final_state
    while parent[s] is not None:
        comb = move_info[s]
        dur = max(durations[i] for i in comb)
        path.append((comb, dur))
        s = parent[s]
    path.reverse()

    # convert combos to 1-based indices and produce start times
    res = []
    cur = 0
    for comb, dur in path:
        # comb is tuple of 0-based indices
        players = [i + 1 for i in comb]
        res.append((cur, players))
        cur += dur
    return res


def find_duration(durations: list[int], c: int) -> int:
    # compute minimal total duration using the same Dijkstra as in gen_solution
    from heapq import heappush, heappop
    N = len(durations)
    if N == 0:
        return 0
    all_on_A = (1 << N) - 1
    start_state = (all_on_A, 0)
    goal_state = (0, 1)
    pq = []
    heappush(pq, (0, start_state[0], start_state[1]))
    dist = {start_state: 0}

    from itertools import combinations

    def subsets_for(mask, side):
        candidates = []
        if side == 0:
            bits = mask
        else:
            bits = (~mask) & all_on_A
        idxs = [i for i in range(N) if (bits >> i) & 1]
        res = []
        for k in range(1, min(c, len(idxs)) + 1):
            for comb in combinations(idxs, k):
                res.append(tuple(comb))
        return res

    while pq:
        cost, mask, side = heappop(pq)
        state = (mask, side)
        if dist.get(state, float('inf')) < cost:
            continue
        if state == goal_state:
            return cost
        for comb in subsets_for(mask, side):
            if side == 0:
                new_mask = mask
                for i in comb:
                    new_mask &= ~(1 << i)
            else:
                new_mask = mask
                for i in comb:
                    new_mask |= (1 << i)
            new_side = 1 - side
            duration = max(durations[i] for i in comb)
            new_cost = cost + duration
            new_state = (new_mask, new_side)
            if new_cost < dist.get(new_state, float('inf')):
                dist[new_state] = new_cost
                heappush(pq, (new_cost, new_mask, new_side))

    # no solution (shouldn't happen)
    return float('inf')
