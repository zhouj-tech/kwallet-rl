"""Named E0 adapters; BF is online and is never called OPT."""

from .env import Action, available

RULES = ("FA-E0-native", "FA-E0-one-flush", "FWF-E0-adapted", "BF-T0.5")


class Rule:
    def __init__(self, name, *, fwf_mode="skip"):
        if name not in RULES or fwf_mode not in {"wait", "skip"}:
            raise ValueError("Unknown rule or FWF mode")
        self.name, self.fwf_mode, self.pointer = name, fwf_mode, 0

    @property
    def domain(self):
        return "native-multi-flush" if self.name == "FA-E0-native" else "one-flush"

    def act(self, c, s, request):
        live = [i for i in range(c.k) if available(s, i)]
        fit = [i for i in live if s.balances[i] >= request]
        if self.name == "BF-T0.5":
            st = min(fit, key=lambda i: (s.balances[i], i)) if fit else c.k
            eligible = [i for i in live if i != st and s.balances[i] < 0.5 * c.w]
            fl = (min(eligible, key=lambda i: (s.balances[i], i)),) if eligible else ()
            return Action(st, fl)
        if request > c.w:
            return Action(c.k)  # impossible request does not trigger FA/FWF flushing
        if self.name.startswith("FA-"):
            if fit:
                return Action(fit[0])
            fl = tuple(live) if self.name == "FA-E0-native" else tuple(live[:1])
            return Action(c.k, fl)
        if self.fwf_mode == "skip":
            candidates = [(self.pointer + j) % c.k for j in range(c.k)]
            self.pointer = next((i for i in candidates if available(s, i)), self.pointer)
        if not available(s, self.pointer):
            return Action(c.k)
        if s.balances[self.pointer] >= request:
            return Action(self.pointer)
        fl = self.pointer
        self.pointer = (self.pointer + 1) % c.k
        # Triggering request is discarded; there is no same-slot retry.
        return Action(c.k, (fl,))
