import heapq
import itertools
from pysat.formula import CNF, IDPool
from pysat.solvers import Minicard
from pysat.card import CardEnc


def gen_solution(durations, c, T):
    """
    SAT-based solver: Maps the problem to K discrete crossing steps.
    """
    if not durations: return []
    N = len(durations)
    v = IDPool()
    cnf = CNF()

    # K is the maximum number of crossings. 2*N is always sufficient.
    K = 2 * N

    # Helper functions for variable IDs
    def at_A(p, k):
        return v.id(f"A_{p}_{k}")  # Chicken p is at Bank A before step k

    def boat_at_A(k):
        return v.id(f"boat_{k}")  # Boat is at Bank A before step k

    def move(p, k):
        return v.id(f"move_{p}_{k}")  # Chicken p is on the boat during step k

    def time(k, t):
        return v.id(f"time_{k}_{t}")  # Global time at the START of step k

    def active(k):
        return v.id(f"act_{k}")  # Step k is a real crossing trip

    # 1. Initial State
    for p in range(1, N + 1):
        cnf.append([at_A(p, 0)])
    cnf.append([boat_at_A(0)])
    cnf.append([time(0, 0)])

    # 2. Transition Logic (for each step k)
    for k in range(K):
        m_k = [move(p, k) for p in range(1, N + 1)]

        # --- Boat/Chicken Synchronization ---
        for p in range(1, N + 1):
            # If p moves, p and boat MUST be on the same side
            cnf.append([-move(p, k), -boat_at_A(k), at_A(p, k)])  # M and Boat@A -> Chicken@A
            cnf.append([-move(p, k), boat_at_A(k), -at_A(p, k)])  # M and Boat@B -> Chicken@B

        # --- Capacity and Activity ---
        # If step is active, at least 1 and at most c chickens move
        cnf.append([-active(k)] + m_k)
        cnf.extend(CardEnc.atmost(lits=m_k, bound=c, vpool=v))
        # If step is not active, zero chickens move
        for p in range(1, N + 1):
            cnf.append([active(k), -move(p, k)])

        # --- State Evolution ---
        # Boat flips bank if active, stays if not
        cnf.append([-active(k), -boat_at_A(k), -boat_at_A(k + 1)])
        cnf.append([-active(k), boat_at_A(k), boat_at_A(k + 1)])
        cnf.append([active(k), -boat_at_A(k), boat_at_A(k + 1)])
        cnf.append([active(k), boat_at_A(k), -boat_at_A(k + 1)])

        for p in range(1, N + 1):
            # Chicken location changes only if they move
            cnf.append([-move(p, k), -at_A(p, k), -at_A(p, k + 1)])
            cnf.append([-move(p, k), at_A(p, k), at_A(p, k + 1)])
            cnf.append([move(p, k), -at_A(p, k), at_A(p, k + 1)])
            cnf.append([move(p, k), at_A(p, k), -at_A(p, k + 1)])

        # --- Time Progression ---
        for t_now in range(T + 1):
            # If not active, T_{k+1} = T_k
            cnf.append([active(k), -time(k, t_now), time(k + 1, t_now)])

            # If active, for each mover p, T_{k+1} >= T_k + duration(p)
            for p in range(1, N + 1):
                d_p = durations[p - 1]
                if t_now + d_p > T:
                    cnf.append([-active(k), -time(k, t_now), -move(p, k)])
                else:
                    # Next step cannot start before current trip arrives
                    for t_illegal in range(t_now + d_p):
                        cnf.append([-active(k), -time(k, t_now), -move(p, k), -time(k + 1, t_illegal)])

            # Monotonicity: Time never goes backwards
            cnf.append([-time(k, t_now)] + [time(k + 1, t_next) for t_next in range(t_now, T + 1)])

        # Each step has exactly one timestamp
        cnf.extend(CardEnc.equals(lits=[time(k, t) for t in range(T + 1)], bound=1, vpool=v))

        # --- Padding/Goal Logic ---
        # If the goal isn't reached, the step MUST be active (enforces progress)
        is_goal_k = v.id(f"goal_{k}")
        cnf.append([is_goal_k] + [at_A(p, k) for p in range(1, N + 1)])
        for p in range(1, N + 1):
            cnf.append([-is_goal_k, -at_A(p, k)])
        cnf.append([is_goal_k, active(k)])

    # 3. Final Goal: All chickens on Bank B at end of step K
    for p in range(1, N + 1):
        cnf.append([-at_A(p, K)])

    # 4. Solver Execution
    with Minicard(bootstrap_with=cnf) as solver:
        if solver.solve():
            model = set(solver.get_model())
            solution = []
            for k in range(K):
                if active(k) in model:
                    t_val = next(t for t in range(T + 1) if time(k, t) in model)
                    movers = [p for p in range(1, N + 1) if move(p, k) in model]
                    solution.append((t_val, sorted(movers)))
                else:
                    break
            return solution
    return None


def find_duration(durations, c):
    """
    Dijkstra-based solver: Guaranteed to find the minimal time.
    """
    import itertools
    N = len(durations)
    start_state = (tuple(range(N)), True)  # (indices of chickens at A, boat is at A)
    pq = [(0, start_state)]
    visited = {start_state: 0}

    while pq:
        d, (chickens_A, boat_A) = heapq.heappop(pq)
        if d > visited.get((chickens_A, boat_A), float('inf')): continue
        if not chickens_A: return d  # Goal state

        current_bank = list(chickens_A) if boat_A else [i for i in range(N) if i not in chickens_A]
        for size in range(1, c + 1):
            for combo in itertools.combinations(current_bank, size):
                move_d = max(durations[i] for i in combo)
                next_d = d + move_d
                next_A = tuple(sorted(set(chickens_A) - set(combo))) if boat_A else tuple(
                    sorted(set(chickens_A) | set(combo)))
                next_state = (next_A, not boat_A)

                if next_d < visited.get(next_state, float('inf')):
                    visited[next_state] = next_d
                    heapq.heappush(pq, (next_d, next_state))
    return -1