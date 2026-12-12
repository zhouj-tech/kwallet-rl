"""E0-v1: one-flush learner domain, explicit native rule domain, no hidden RNG."""

from dataclasses import asdict, dataclass
import math

CONTRACT = "KWALLET-E0-v1"


@dataclass(frozen=True)
class Config:
    k: int = 24
    C: float = 1200
    F: int = 3
    horizon: int = 1000
    fee: float = 10

    def __post_init__(self):
        if (
            type(self.k) is not int
            or type(self.F) is not int
            or type(self.horizon) is not int
            or min(self.k, self.F, self.horizon) < 1
            or not math.isfinite(self.C)
            or self.C <= 0
            or not math.isfinite(self.fee)
            or self.fee != 10
        ):
            raise ValueError("Invalid E0 config; fee must be 10")

    @property
    def w(self):
        return self.C / self.k


@dataclass(frozen=True)
class State:
    t: int
    balances: tuple
    due: tuple  # 0 if available; otherwise first decision time with restored balance
    settled: float = 0
    flushes: int = 0
    replenished: float = 0
    removed_at_flush: float = 0
    oversize: int = 0
    unavailable: int = 0
    insufficient: int = 0
    noop: int = 0


@dataclass(frozen=True)
class Action:
    settle: int  # 0..k-1, k=NOOP; no negative-index alias
    flush: tuple = ()


def initial(c):
    return State(0, (c.w,) * c.k, (0,) * c.k)


def encode(settle, flush, k):
    if any(type(a) is not int or not 0 <= a <= k for a in (settle, flush)):
        raise ValueError("Action columns must be integers in [0,k]")
    return settle * (k + 1) + flush


def decode(code, k):
    if type(code) is not int or not 0 <= code < (k + 1) ** 2:
        raise ValueError("Joint action out of range")
    return divmod(code, k + 1)


def action_pair(settle, flush, k):
    encode(settle, flush, k)
    return Action(settle, () if flush == k else (flush,))


def available(s, i):
    return s.due[i] == 0


def accounting(c, s):
    pending = [i for i, d in enumerate(s.due) if d]
    lhs = c.C + s.replenished
    rhs = sum(s.balances) + s.settled + s.removed_at_flush
    return {
        "Money": s.settled - c.fee * s.flushes,
        "settled": s.settled,
        "executed_flushes": s.flushes,
        "pending_count": len(pending),
        "pending_value": len(pending) * c.w,
        "pending_value_definition": "full replacement collateral not yet available; not terminal profit",
        "balance_identity_lhs": lhs,
        "balance_identity_rhs": rhs,
        "balance_identity_error": lhs - rhs,
        "drops": s.oversize + s.unavailable + s.insufficient + s.noop,
        "rejection_counts": {
            k: getattr(s, k) for k in ("oversize", "unavailable", "insufficient", "noop")
        },
    }


def validate(c, s):
    if (
        len(s.balances) != c.k
        or len(s.due) != c.k
        or not 0 <= s.t <= c.horizon
        or any(not math.isfinite(b) or b < 0 or b > c.w for b in s.balances)
        or any(d != 0 and (d <= s.t or d > s.t + c.F) for d in s.due)
        or any(d and b != 0 for b, d in zip(s.balances, s.due))
    ):
        raise ValueError("Invalid pre-decision state")
    if not math.isclose(accounting(c, s)["balance_identity_error"], 0, abs_tol=1e-7):
        raise ValueError("Collateral accounting identity failed")


def transition(c, s, request, action, *, domain="one-flush"):
    validate(c, s)
    if s.t >= c.horizon:
        raise ValueError("Episode already terminal")
    if not math.isfinite(request) or request <= 0:
        raise ValueError("Requests must be positive finite values")
    if domain not in {"one-flush", "native-multi-flush"}:
        raise ValueError("Unknown action domain")
    if (
        type(action.settle) is not int
        or not 0 <= action.settle <= c.k
        or any(type(i) is not int or not 0 <= i < c.k for i in action.flush)
        or len(set(action.flush)) != len(action.flush)
        or (domain == "one-flush" and len(action.flush) > 1)
    ):
        raise ValueError("Action outside declared domain")
    b, due = list(s.balances), list(s.due)
    flushed, removed = [], 0
    for i in action.flush:
        if available(s, i):
            removed += b[i]
            b[i], due[i] = 0, s.t + c.F
            flushed.append(i)
    chosen = action.settle
    if request > c.w:
        rejection = "oversize"
    elif chosen == c.k:
        rejection = "noop"
    elif due[chosen]:
        rejection = "unavailable"
    elif b[chosen] < request:
        rejection = "insufficient"
    else:
        rejection = None
    settled = request if rejection is None else 0
    if settled:
        b[chosen] -= request
    t = s.t + 1
    replenished = 0
    for i in range(c.k):
        if due[i] and due[i] <= t:
            b[i], due[i] = c.w, 0
            replenished += c.w
    counters = {
        n: getattr(s, n) + (rejection == n)
        for n in ("oversize", "unavailable", "insufficient", "noop")
    }
    nxt = State(
        t,
        tuple(b),
        tuple(due),
        s.settled + settled,
        s.flushes + len(flushed),
        s.replenished + replenished,
        s.removed_at_flush + removed,
        **counters,
    )
    validate(c, nxt)
    reward = settled / 1000 - 0.02 * (rejection is not None) - 0.01 * len(flushed)
    info = {
        "contract": CONTRACT,
        "domain": domain,
        "state_before": asdict(s),
        "request": request,
        "requested_action": asdict(action),
        "executed_action": {"settle": chosen if settled else None, "flush": flushed},
        "settle_result": settled,
        "rejection_category": rejection,
        "flush_fee": c.fee * len(flushed),
        "reward": reward,
        "Money_increment": settled - c.fee * len(flushed),
        "timers": {"before_due": list(s.due), "after_due": list(nxt.due)},
        "state_after": asdict(nxt),
        "terminal": t == c.horizon,
        "terminal_accounting": accounting(c, nxt),
    }
    return nxt, reward, info


def legal_masks(c, s, request):
    # Independent Cartesian masks. Same-wallet joint choices remain legal but can fail
    # settlement after a flush; excluding them would make IFAC's support conditional.
    settle = [available(s, i) and s.balances[i] >= request for i in range(c.k)] + [True]
    flush = [available(s, i) for i in range(c.k)] + [True]
    return settle, flush


def theory_offline_slots(t, F):
    """Theory reference (t,t+F], distinct from E0 [t,t+F). Not a guarantee transfer."""
    return tuple(range(t + 1, t + F + 1))
