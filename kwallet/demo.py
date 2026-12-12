"""A four-request hand check of the event order. Standard library only."""

from .env import Config, accounting, action_pair, initial, transition


def main():
    cfg = Config(k=2, C=100, F=3, horizon=4)
    print("Two wallets start at 50. A flush costs 10 and returns after three steps.")
    for label, first in (("Same wallet", (0, 0)), ("Different wallets", (1, 0))):
        state = initial(cfg)
        print(f"\n{label}")
        print(" t  request  settle  flush   paid  rejection     balance after step  Money")
        for amount, (s, f) in zip((30, 20, 40, 50), (first, (1, 2), (1, 2), (0, 2))):
            before = state.t
            state, _, info = transition(cfg, state, amount, action_pair(s, f, cfg.k))
            status = ["offline" if due else f"{b:.0f}" for b, due in zip(state.balances, state.due)]
            choice = "-" if f == cfg.k else str(f)
            result = info["rejection_category"] or "-"
            print(
                f"{before:2} {amount:8} {s:7} {choice:>6} {info['settle_result']:5}  "
                f"{result:12}  {', '.join(status):18}  {accounting(cfg, state)['Money']:5.0f}"
            )


if __name__ == "__main__":
    main()
