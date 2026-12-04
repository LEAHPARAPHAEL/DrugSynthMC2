"""Scoring layer: one `Scorer` per objective (Lipinskiness, Vina docking,
AiZynthFinder synthesis), a registry to build them by name, and a score cache.

Kept import-light on purpose: importing `dsmc.scoring` does not import docking,
AiZynthFinder or RDKit; each scorer imports what it needs when first used.
"""
