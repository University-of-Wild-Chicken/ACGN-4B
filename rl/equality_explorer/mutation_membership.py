"""Normalized mutation-menu membership used to decide whether a rewrite can seed search."""


def normalize_menu(options, context, normalize, verify):
    """Keep all proposal slots; only fully resolved menus can establish nonmembership."""
    keys = {}
    unresolved = []
    for candidate in options:
        try:
            result = normalize(context, candidate)
        except RuntimeError as error:
            # The Java normalizer reports rejected expressions and infrastructure
            # failures separately. Only an expression failure with an independent
            # untyped verifier verdict can be represented as an unusable option.
            detail = str(error)
            if not detail.startswith(("Cannot normalize resolved formula ", "Type error", "Syntax error")):
                raise
            verdict = verify(candidate)
            if (verdict["typed"] is not False or verdict["accepted"] is not False
                    or verdict["status"] not in {"TYPE_ERROR", "INVALID_PREDICATE"}):
                raise
            keys[candidate] = None
            continue
        keys[candidate] = result["normalized_sha256"]
        if result.get("unresolved_obligations"):
            unresolved.append(candidate)
    return keys, unresolved


def root_support(menu):
    if menu.get("unresolved_menu"):
        return None
    return {menu["keys"][text] for text in menu["uniform32"]}


def proven_outside(key, support):
    return key is not None and support is not None and key not in support
