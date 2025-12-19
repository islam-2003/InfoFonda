from pysat.formula import CNF, IDPool
from pysat.card import CardEnc
from pysat.solvers import Minicard


def gen_solution(durations: list[int], c: int, T: int):
    N = len(durations)
    if N == 0:
        return []

    M = 2 * N + 1
    v = IDPool()
    cnf = CNF()

    def A(p, k): return v.id(("A", p, k))
    def DEP(p, k): return v.id(("DEP", p, k))
    def DIR(k): return v.id(("DIR", k))
    def DUR(k, d): return v.id(("DUR", k, d))

    def USED(k): return v.id(("USED", k))

    # Initial positions
    for p in range(N):
        cnf.append([A(p, 0)])

    # Exactly one duration per move
    for k in range(M):
        ds = list(set(durations))
        cnf.append([DUR(k, d) for d in ds])
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                cnf.append([-DUR(k, ds[i]), -DUR(k, ds[j])])

    # Capacity constraint
    for k in range(M):
        cnf.extend(CardEnc.atmost(
            lits=[DEP(p, k) for p in range(N)],
            bound=c,
            vpool=v
        ).clauses)

    # Depart only from correct side
    for k in range(M):
        for p in range(N):
            cnf.append([-DEP(p, k), -DIR(k), A(p, k)])
            cnf.append([-DEP(p, k), DIR(k), -A(p, k)])



    # Position updates
    for k in range(M - 1):
        for p in range(N):
            cnf.append([-DEP(p, k), -A(p, k), -A(p, k + 1)])
            cnf.append([-DEP(p, k), A(p, k), A(p, k + 1)])
            cnf.append([DEP(p, k), -A(p, k), A(p, k + 1)])
            cnf.append([DEP(p, k), A(p, k), -A(p, k + 1)])

    # Duration ≥ all chicken durations
    for k in range(M):
        for p in range(N):
            Ti = durations[p]
            for d in durations:
                if d < Ti:
                    cnf.append([-DEP(p, k), -DUR(k, d)])
    # Direction consistency
    for k in range(M - 1):
        cnf.append([-USED(k), -USED(k + 1), -DIR(k), DIR(k + 1)])
        cnf.append([-USED(k), -USED(k + 1), DIR(k), -DIR(k + 1)])

    # If a move is used, at least one chicken is on the boat
    for k in range(M):
        cnf.append([-USED(k)] + [DEP(p, k) for p in range(N)])

    for k in range(M):
        for p in range(N):
            cnf.append([-DEP(p, k), USED(k)])

    for k in range(M - 1):
        cnf.append([-USED(k + 1), USED(k)])

    for k in range(M):
        for d in set(durations):
            cnf.append([-DUR(k, d), USED(k)])

    # Goal: all chickens on B at end
    for p in range(N):
        cnf.append([-A(p, M - 1)])

    with Minicard(bootstrap_with=cnf) as solver:
        if not solver.solve():
            return None
        model = set(solver.get_model())

    # Decode solution
    time = 0
    res = []
    for k in range(M):
        if USED(k) not in model:
            break

        chickens = [p + 1 for p in range(N) if DEP(p, k) in model]
        d = max(durations[p - 1] for p in chickens)

        if time + d > T:
            return None

        res.append((time, chickens))
        time += d

    if time > T:
        return None

    return res


def find_duration(durations, c):
    lo, hi = 0, sum(durations)
    while lo < hi:
        mid = (lo + hi) // 2
        if gen_solution(durations, c, mid) is not None:
            hi = mid
        else:
            lo = mid + 1
    return lo
