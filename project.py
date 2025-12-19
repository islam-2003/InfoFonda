from itertools import combinations
from heapq import heappush, heappop
from pysat.formula import CNF, IDPool
from pysat.solvers import Minicard


# ------------------------------------------------------------
# SAT reduction for ONE crossing (this is the reduction of Q1)
# ------------------------------------------------------------

def sat_feasible_crossing(chickens, durations, c):
    """
    SAT instance encoding:
    - at least one chicken rows
    - at most c chickens on the boat
    """

    if not chickens:
        return False
    if len(chickens) > c:
        return False

    v = IDPool()
    cnf = CNF()

    def DEP(p):
        return v.id(("DEP", p))

    # At least one chicken
    cnf.append([DEP(p) for p in chickens])

    # At most C chickens
    # (already ensured by generation, but encoded for correctness)
    for comb in combinations(chickens, c + 1):
        cnf.append([-DEP(p) for p in comb])

    with Minicard(bootstrap_with=cnf) as solver:
        return solver.solve()


# Q2 — Constrained problem: ≤ T

def gen_solution(durations, c, T):
    """
    Returns:
      - None if no solution finishing by time T exists
      - Otherwise, a list of (t, [chickens]) departures
    """

    N = len(durations)
    all_chicks = frozenset(range(1, N + 1))

    # State = (time, A_side, boat_side, path)
    # boat_side: 'A' or 'B'
    pq = []
    heappush(pq, (0, all_chicks, 'A', []))

    best_time = {}

    while pq:
        time, A_side, side, path = heappop(pq)

        # Dominance pruning
        state = (A_side, side)
        if state in best_time and best_time[state] <= time:
            continue
        best_time[state] = time

        # If all chickens are on B, we are done
        if not A_side:
            # Final safety check: real completion time
            end_time = 0
            for t, S in path:
                d = max(durations[p - 1] for p in S)
                end_time = max(end_time, t + d)
            if end_time <= T:
                return path
            else:
                continue

        # Determine available chickens
        if side == 'A':
            available = A_side
        else:
            available = all_chicks - A_side

        # Try all legal subsets
        for k in range(1, min(c, len(available)) + 1):
            for S in combinations(available, k):
                S = frozenset(S)

                # SAT feasibility check (Q1 reduction)
                if not sat_feasible_crossing(S, durations, c):
                    continue

                d = max(durations[p - 1] for p in S)
                new_time = time + d

                if new_time > T:
                    continue

                # Apply move
                if side == 'A':
                    new_A = A_side - S
                    new_side = 'B'
                else:
                    new_A = A_side | S
                    new_side = 'A'

                new_path = path + [(time, sorted(S))]
                heappush(pq, (new_time, new_A, new_side, new_path))

    return None


# Q3 — Optimization: find minimal T


def find_duration(durations, c):
    lo, hi = 0, sum(durations)

    while lo < hi:
        mid = (lo + hi) // 2
        if gen_solution(durations, c, mid) is not None:
            hi = mid
        else:
            lo = mid + 1

    return lo
