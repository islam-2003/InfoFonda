from pysat.formula import CNF, IDPool
from pysat.solvers import Minicard
from pysat.card import CardEnc


def gen_solution(durations, c, T):
    if not durations:
        return []

    N = len(durations)
    v = IDPool()
    cnf = CNF()
    K = 2 * N

    # Variable mapping
    def at_A(p, k):
        return v.id(f"A_{p}_{k}")

    def boat_A(k):
        return v.id(f"b_{k}")

    def move(p, k):
        return v.id(f"m_{p}_{k}")

    def time(k, t):
        return v.id(f"t_{k}_{t}")

    def active(k):
        return v.id(f"act_{k}")

    # Initialization
    for p in range(1, N + 1):
        cnf.append([at_A(p, 0)])
    cnf.append([boat_A(0)])
    cnf.append([time(0, 0)])

    for k in range(K):
        m_k = [move(p, k) for p in range(1, N + 1)]

        for p in range(1, N + 1):
            # Location requirements for boarding
            cnf.append([-move(p, k), -boat_A(k), at_A(p, k)])
            cnf.append([-move(p, k), boat_A(k), -at_A(p, k)])

        # Capacity and activity constraints
        cnf.append([-active(k)] + m_k)
        cnf.extend(CardEnc.atmost(lits=m_k, bound=c, vpool=v))
        for p in range(1, N + 1):
            cnf.append([active(k), -move(p, k)])

        # Boat transitions
        cnf.append([-active(k), -boat_A(k), -boat_A(k + 1)])
        cnf.append([-active(k), boat_A(k), boat_A(k + 1)])
        cnf.append([active(k), -boat_A(k), boat_A(k + 1)])
        cnf.append([active(k), boat_A(k), -boat_A(k + 1)])

        for p in range(1, N + 1):
            # Movement and position transitions
            cnf.append([-move(p, k), -at_A(p, k), -at_A(p, k + 1)])
            cnf.append([-move(p, k), at_A(p, k), at_A(p, k + 1)])
            cnf.append([move(p, k), -at_A(p, k), at_A(p, k + 1)])
            cnf.append([move(p, k), at_A(p, k), -at_A(p, k + 1)])

        # Time logic
        for t in range(T + 1):
            cnf.append([active(k), -time(k, t), time(k + 1, t)])
            for p in range(1, N + 1):
                d_p = durations[p - 1]
                if t + d_p > T:
                    cnf.append([-active(k), -time(k, t), -move(p, k)])
                else:
                    for t_illegal in range(t + d_p):
                        cnf.append([-active(k), -time(k, t), -move(p, k), -time(k + 1, t_illegal)])

            # Monotonicity
            cnf.append([-time(k, t)] + [time(k + 1, tn) for tn in range(t, T + 1)])

        cnf.extend(CardEnc.equals(lits=[time(k, t) for t in range(T + 1)], bound=1, vpool=v))

        # Goal progress enforcement
        is_done = v.id(f"done_{k}")
        cnf.append([is_done] + [at_A(p, k) for p in range(1, N + 1)])
        for p in range(1, N + 1):
            cnf.append([-is_done, -at_A(p, k)])
        cnf.append([is_done, active(k)])

    for p in range(1, N + 1):
        cnf.append([-at_A(p, K)])

    with Minicard(bootstrap_with=cnf) as solver:
        if solver.solve():
            model = set(solver.get_model())
            res = []
            for k in range(K):
                if active(k) in model:
                    t_val = next(t for t in range(T + 1) if time(k, t) in model)
                    movers = [p for p in range(1, N + 1) if move(p, k) in model]
                    res.append((t_val, sorted(movers)))
                else:
                    break
            return res
    return None


def find_duration(durations, c):
    if not durations:
        return 0

    # Upper bound for search
    high = max(sum(durations) * 2, 2 * len(durations) * max(durations))
    low, best_t = 0, -1

    while low <= high:
        mid = (low + high) // 2
        if gen_solution(durations, c, mid) is not None:
            best_t = mid
            high = mid - 1
        else:
            low = mid + 1

    return best_t
