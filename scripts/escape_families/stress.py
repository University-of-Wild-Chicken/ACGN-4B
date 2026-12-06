"""Probe archived or new resolved pairs at larger scopes under original declarations."""

CARDINALITY_TESTS = ((8, 3), (8, 4), (16, 4))
CLOSURE_TESTS = ((8, 4),)


def stress_pair(
    request,
    *,
    pair_id,
    context,
    source,
    candidate,
    source_tree=None,
    candidate_tree=None,
    deadline=30,
    include_closure=True
):
    """Parse missing trees; select probes by AST operators. An empty list means outside the selection."""
    if source_tree is None or candidate_tree is None:
        trees = request(id=pair_id, context=context, source=source, candidate=candidate)
        source_tree, candidate_tree = (
            trees[k]["tree"] for k in ("source", "candidate")
        )

    def tags(t):
        yield t[0]
        for child in t[1:]:
            yield from tags(child)

    operators = set(tags(source_tree)) | set(tags(candidate_tree))
    if "CARDINALITY" in operators:
        tests = CARDINALITY_TESTS
    elif include_closure and {"CLOSURE", "RCLOSURE"} & operators:
        tests = CLOSURE_TESTS
    else:
        return []
    return [
        request(
            deadline=deadline,
            id=pair_id,
            context=context,
            source=source,
            candidate=candidate,
            scope=scope,
            bitwidth=width,
        )
        for scope, width in tests
    ]
