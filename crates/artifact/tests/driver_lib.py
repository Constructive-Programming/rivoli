"""What the vendoring drivers beside this file share. Imported with an explicit `sys.path`
insert of this directory, because the drivers run under `python -I`, which drops it."""


def fnv1a(data: bytes) -> int:
    """FNV-1a/64, matching `rivoli_core::hash::fnv1a` exactly.

    Emitted so a Rust gate can RECOMPUTE it from the live file it is about to score against,
    rather than trusting a number in a file beside it. `sha256` is kept too -- it is what a human
    compares against the upstream repo -- but nothing in the tree can recompute it without a
    `sha2` dependency, which is the wrong trade for pinning a fixture.
    """
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h
