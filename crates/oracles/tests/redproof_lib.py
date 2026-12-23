#!/usr/bin/env python3
"""**The shared red-proof runner of the anchor self-tests** (stdlib only). A plant is judged by its
whole red set AND by the text of each fault: every declared tag maps to a fragment its message must
contain, so a check that reddens for another reason than the one the plant targets fails the proof.
`check` is the assertion the anchor modules use instead of `assert`: it raises under `python -O`."""

FINAL_LINE = "ALL PLANTS RED, CLEAN GREEN"
FAULT_PRINT_CHARS = 400


def check(condition, message):
    """Raises AssertionError carrying `message` when `condition` is false, whatever `-O` says."""
    if not condition:
        raise AssertionError(message)


def outcome(tag, fn):
    """`{}` when `fn()` passes, `{tag: message}` when it raises AssertionError."""
    try:
        fn()
    except AssertionError as e:
        return {tag: str(e)}
    return {}


def _fragments(declared):
    return declared if isinstance(declared, tuple) else (declared,)


def judge(label, failures, evidence, declared):
    """`failures` `{tag: message}` observed against `declared` `{tag: fragment or tuple of fragments}`:
    equal tag sets, and every message contains each of its fragments. Prints both columns so
    left/right is read, not just tags."""
    print(f"{label}: red {sorted(failures)}, declared {sorted(declared)}; {evidence}")
    for tag, message in sorted(failures.items()):
        print(f"    [{tag}] {message[:FAULT_PRINT_CHARS]}")
    check(set(failures) == set(declared), f"{label}: reddened {sorted(failures)}, declared {sorted(declared)}")
    wrong = {tag: missing for tag, fragments in declared.items()
             if (missing := [f for f in _fragments(fragments) if f not in failures[tag]])}
    check(not wrong, f"{label}: fault text lacks its declared fragment: {wrong}")


def run_plants(plants, base):
    """Each `(label, plant, declared)`: `plant(*base)` returns `(failures, evidence)` and is judged;
    the final line prints only when every plant matched."""
    for label, plant, declared in plants:
        judge(label, *plant(*base), declared)
    print(FINAL_LINE)
