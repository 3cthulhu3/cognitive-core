"""Representation layer: Vector Symbolic Architecture with torchhd (MAP model).

Three things are encoded:
  * predicate vector = superposition of semantic features (synonyms are similar)
  * structure vector = expression trees; entities are encoded by their role
                       signatures instead of their names, so only the relational
                       skeleton remains (used for analogical retrieval)
  * surface vector   = entity attributes (used for surface similarity)
"""
from __future__ import annotations

import hashlib

import torch
import torchhd

from .kb import PRED_FEATURES, Domain, Expr, is_expr, subexprs


def _stable_seed(name: str, seed: int) -> int:
    h = hashlib.blake2b(f"{seed}:{name}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") & 0x7FFF_FFFF_FFFF_FFFF


class VSA:
    def __init__(self, dim: int = 10_000, seed: int = 0):
        self.dim, self.seed = dim, seed
        self._atoms: dict[str, torch.Tensor] = {}
        self._preds: dict[str, torch.Tensor] = {}
        self._sim_cache: dict[tuple[str, str], float] = {}

    # --- primitives ---------------------------------------------------------
    def atom(self, name: str):
        if name not in self._atoms:
            g = torch.Generator().manual_seed(_stable_seed(name, self.seed))
            self._atoms[name] = torchhd.random(1, self.dim, vsa="MAP", generator=g)[0]
        return self._atoms[name]

    def pred(self, p: str):
        if p not in self._preds:
            feats = PRED_FEATURES.get(p, []) + [f"id:{p}"]
            self._preds[p] = torchhd.multiset(torch.stack([self.atom("f:" + f) for f in feats]))
        return self._preds[p]

    def pred_sim(self, p: str, q: str) -> float:
        if p == q:
            return 1.0
        key = (p, q) if p < q else (q, p)
        if key not in self._sim_cache:
            self._sim_cache[key] = float(torchhd.cosine_similarity(self.pred(p), self.pred(q)))
        return self._sim_cache[key]

    # --- structure encoding -------------------------------------------------
    def role_signatures(self, d: Domain) -> dict:
        """Role signature of each entity: which predicates it appears in, and at
        which argument position.

        sig(v) = sum over (v is the i-th argument of P) of  P ⊗ position_i
        The name is dropped and the relational context is kept (similar to one
        Weisfeiler-Lehman step). The first version encoded every entity with a
        single shared 'ENTITY' atom; that reduced each domain to a bag of
        predicates and made retrieval weak (see method 'bag' in the evaluation).
        """
        acc: dict = {}
        for f in d.facts:
            for s in subexprs(f):
                for i, a in enumerate(s[1:], start=1):
                    if not is_expr(a):
                        r = torchhd.bind(self.pred(s[0]), self.atom(f"position:{i}"))
                        acc[a] = acc[a] + r if a in acc else r
        return {k: v / v.norm() for k, v in acc.items()}

    def encode_structure(self, e: Expr, sigs: dict):
        """enc(P(a1..an)) = P ⊗ sum_i rho^i(enc(a_i)); for an entity, enc = role signature."""
        args = []
        for i, a in enumerate(e[1:], start=1):
            v = self.encode_structure(a, sigs) if is_expr(a) else sigs[a]
            args.append(torchhd.permute(v, shifts=i))
        bundle = torch.stack(args).sum(0) if len(args) > 1 else args[0]
        v = torchhd.bind(self.pred(e[0]), bundle)
        return v / v.norm()

    def domain_structure(self, d: Domain, role_signatures: bool = True):
        """role_signatures=False: every entity is the same 'ENTITY' atom (the first
        version, kept as the 'bag' baseline in the evaluation)."""
        if role_signatures:
            sigs = self.role_signatures(d)
        else:
            sigs = {e: self.atom("ENTITY") for e in d.entities}
        return torch.stack([self.encode_structure(f, sigs) for f in d.facts]).sum(0)

    def domain_surface(self, d: Domain):
        vs = []
        for attrs in d.entities.values():
            if attrs:
                vs.append(torchhd.multiset(torch.stack([self.atom("a:" + a) for a in sorted(attrs)])))
        return torchhd.multiset(torch.stack(vs))

    @staticmethod
    def cos(a, b) -> float:
        return float(torchhd.cosine_similarity(a, b))
