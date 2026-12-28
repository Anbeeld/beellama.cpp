"""Deterministic selection over complete immutable assignments."""
from dataclasses import dataclass
import json
import math
from collections import Counter
from .resources import canonical_json, digest
from .schemas import parameters

INSUFFICIENT_BUDGET = 'insufficient budget for control, one donor, confirmation and publication'


@dataclass(frozen=True)
class State:
    assignment: tuple
    provenance_json: bytes

    @classmethod
    def create(cls, assignment, provenance):
        if not assignment or any(not isinstance(k,str) or not isinstance(v,str) or not k or not v for k,v in assignment.items()):
            raise ValueError('state requires complete named candidate assignment')
        return cls(tuple(sorted(assignment.items())),canonical_json(provenance))

    @property
    def state_id(self):
        return digest({'assignment':self.assignment,'provenance':json.loads(self.provenance_json)})


SCREEN = 8192
PRIORS = {
    codec: row for codecs, row in (
        ('IQ2_XXS IQ2_XS IQ2_S Q2_K', ((32,.5),(16,1.),(16,.75),(32,.4),(16,.5),(64,.4))),
        ('IQ3_XXS IQ3_S Q3_K', ((32,.4),(32,.5),(16,.7),(64,.1),(16,.5),(64,.4))),
        ('IQ4_XS IQ4_NL Q4_K Q4_0 Q4_1', ((64,.5),(128,.5),(16,.75),(32,.75),(32,.5),(16,.5))),
        ('Q5_K Q5_0 Q5_1 Q6_K', ((16,.75),(32,.75),(16,.5),(32,.5),(16,1.),(32,1.))),
        ('Q8_0', ((32,.75),(16,.75),(32,.5),(16,.5),(32,1.),(16,1.))),
    ) for codec in codecs.split()
}


def priors(inventory):
    maps, substitutions = [], []
    for index in range(6):
        proposal = {}
        for name, detail in sorted(inventory.items()):
            if not detail['mutable']:
                continue
            row = PRIORS.get(detail['qtype'], ())
            columns = detail['shape'][1]
            cell = row[index] if row else None
            if cell and columns % cell[0]:
                replacement = next((x for x in row if not columns % x[0]), None)
                substitutions.append(dict(tensor=name, global_index=index+1, requested=cell, actual=replacement))
                cell = replacement
            proposal[name] = (dict(generator='sinq', strip_width=cell[0], iterations=16,
                                   strength=cell[1]) if cell else None)
        maps.append(proposal)
    if not any(maps[0].values()):
        raise ValueError('no legal conditioned map')
    return maps, substitutions


def beats(score, previous):
    return score < previous - max(1e-7, .001 * previous)


def direct_recipe(specs):
    selected = {n:parameters(p) for n,p in sorted(specs.items()) if p is not None}
    if not selected or any(not p['strength'] for p in selected.values()):
        raise ValueError('a positive ordinary conditioned assignment is required')
    counts = Counter(map(canonical_json, selected.values()))
    default = json.loads(min(counts, key=lambda k: (-counts[k], k)))
    return dict(schema_version=2, defaults=default, targets=dict(include=list(selected)),
                overrides=[dict(selector=dict(tensor=n), parameters=p)
                           for n,p in selected.items() if p != default])


@dataclass(frozen=True)
class Trial:
    label: str
    rung: int
    ordinal: int
    state: State

    def rank(self, scores):
        return scores[self.state.state_id], self.ordinal, self.state.state_id


def ladder(inventory, provenance, budget, generate, evaluate, admit, slots, confirmed=None):
    """Replay decisions in proposal order. Only new globals can invoke generate."""
    maps, substitutions = priors(inventory)
    layers = 1 + max(d['layer'] for d in inventory.values() if d['block_kind'])
    globals_, mixes, skipped, decisions = [], [], [], []
    seen, scores, proposals = {}, {}, {}
    stale = ordinal = 0
    stop = 'exhausted'

    def rank(trial):
        return trial.rank(scores)

    def screen(items, rung):
        nonlocal ordinal, stop
        batch, resolved = [], []
        for label, assignment in items:
            ordinal += 1
            state = State.create(assignment, provenance)
            if state.state_id in seen:
                skipped.append(dict(label=label, duplicate=seen[state.state_id].label))
                resolved.append(seen[state.state_id])
                continue
            if rung in (2,4) and budget is not None and len(scores)+len(batch) >= budget:
                stop = 'budget'
                break
            if rung in (2,4) and not admit(label, rung, len(batch)+1):
                stop = 'deadline reserve'
                break
            trial = Trial(label, rung, ordinal, state)
            seen[state.state_id] = trial
            batch.append(trial)
            resolved.append(trial)
        if batch:
            values = evaluate(batch, SCREEN)
            for trial, score in zip(batch, values, strict=True):
                if not math.isfinite(score) or score < 0:
                    raise ValueError('invalid screen score')
                scores[trial.state.state_id] = score
        return resolved

    def global_items(rung):
        nonlocal ordinal, stop
        items, pending = [], []
        for index in (rung-1, rung):
            label, spec = f'G{index+1}', maps[index]
            original = proposals.setdefault(digest(spec),label)
            items.append((label,spec,original))
            if original == label:
                pending.append(label)
        if budget is not None:
            remaining = budget - len(scores)
            if len(pending) > remaining:
                stop = 'budget'
                pending = pending[:remaining]
        while pending and not admit(pending[-1], rung, len(pending)):
            stop = 'deadline reserve'
            pending.pop()
        for label,spec,original in items:
            if original != label:
                skipped.append(dict(label=label, duplicate=original))
                ordinal += 1
            elif label in pending:
                yield label, generate(label,spec)
            else:
                break

    def mix(a, b, choose_a):
        other = dict(b.state.assignment)
        return {n: key if choose_a(inventory[n]) else other[n] for n,key in a.state.assignment}

    for rung in range(1, 6):
        before, count = min(scores.values(), default=math.inf), len(scores)
        if rung in (1,3,5):
            globals_.extend(screen(global_items(rung), rung))
            globals_.sort(key=rank)
        elif len(globals_) < 2:
            skipped.append(dict(rung=rung, reason='insufficient donors'))
        elif rung == 2:
            a, b = globals_[:2]
            masks = [('depth', lambda d: d['layer'] < layers//2),
                     ('type', lambda d: d['block_kind'] == 'full_attention')]
            items = [(kind+'_'+order, mix(x,y,mask)) for kind,mask in masks
                     for order,x,y in [('AB',a,b),('BA',b,a)]]
            mixes.extend(screen(items, rung))
        else:
            donors = globals_[:3]
            current = donors[0]
            for band in range(8):
                lo, hi = band*layers//8, (band+1)*layers//8
                if lo == hi:
                    continue
                parent = current
                items = [(f'band_{band}_{donor.label}', mix(donor,parent,
                          lambda d: lo <= d['layer'] < hi)) for donor in donors[1:]]
                alternatives = screen(items, rung)
                if stop == 'deadline reserve' or not alternatives:
                    break
                best = min(alternatives, key=rank)
                if beats(rank(best)[0], rank(parent)[0]):
                    current = best
                    mixes.append(best)
                decisions.append(dict(band=band, start=lo, end=hi, parent=parent.label,
                                      alternatives=[x.label for x in alternatives], accepted=current.label))
                if stop == 'budget':
                    break
        if stop in ('deadline reserve', 'budget'):
            break
        if rung >= 3 and len(scores) > count:
            stale = 0 if beats(min(scores.values()), before) else stale+1
            if stale == 2:
                stop = 'plateau'
                break

    if not globals_:
        if stop == 'deadline reserve':
            raise TimeoutError(INSUFFICIENT_BUDGET)
        raise ValueError('no screened conditioned global')
    capacity = slots()
    finalists = globals_[:min(3, capacity)]
    # Every mixed tensor comes from a generated global. A complete assignment
    # differing from every global therefore needs at least two donors.
    eligible = [m for m in mixes if m not in globals_ and beats(rank(m)[0], rank(globals_[0])[0])]
    if eligible and capacity >= 4:
        finalists.append(min(eligible, key=rank))
    full = dict(confirmed or {})
    pending = [x for x in finalists if x.state.state_id not in full]
    if pending:
        full.update(zip((x.state.state_id for x in pending), evaluate(pending, 0), strict=True))

    # Replay the margin at confirmation time. A later global can narrow a
    # winning mix's margin without actually improving on its full score.
    best_global = math.inf
    candidates = []
    for state_id, score in full.items():
        if not math.isfinite(score) or score < 0:
            raise ValueError('invalid confirmation score')
        trial = seen[state_id]
        if trial in globals_:
            best_global = min(best_global, score)
        elif not beats(score, best_global):
            continue
        candidates.append(trial)
    winner = min(candidates, key=lambda x: x.rank(full))
    ranked = sorted((seen[k] for k in full), key=lambda x: x.rank(full))
    return winner, dict(stop_reason=stop, skipped=skipped, substitutions=substitutions,
                        bands=decisions, plateau_count=stale, reserved_slots=capacity,
                        global_ranking=[x.label for x in globals_],
                        confirmations=[dict(label=x.label, score=x.rank(full)[0],
                                            state_id=x.state.state_id) for x in ranked])
