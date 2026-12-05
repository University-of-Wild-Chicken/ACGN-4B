"""Exercise the live oracle. Run as python -m equality_explorer.check_verifier CLASSES SOURCE_ROOT."""
import argparse
import json

from .verifier import Verifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes")
    parser.add_argument("source_root")
    args = parser.parse_args()
    ctx = "sig S0 { F0: set S0 }"
    dependent = "sig S0 {} sig S1 in S0 {}"
    cases = [
        ("dual", ctx, "some S0", "not no S0", "BOUNDED_EQUIVALENT", 1.1),
        ("canonical_difference", ctx, "no F0", "no V0: S0 | some V0.F0", "BOUNDED_EQUIVALENT", 1.1),
        ("contextual", dependent + " fact { S0=S1 }", "some S0", "some S1", "BOUNDED_EQUIVALENT", 1.1),
        ("counterexample", dependent, "some S0", "some S1", "COUNTEREXAMPLE", 0.1),
        ("inconsistent", ctx + " fact { some S0 and no S0 }", "some S0", "not no S0", "INCONSISTENT_CONTEXT", 0.1),
        ("one_sided", ctx + " fact { no S0 }", "some S0", "not no S0", "ONE_SIDED_SOURCE", 0.1),
        ("alpha", ctx, "all V0:S0 | some V0.F0", "all V1:S0 | some V1.F0", "ALPHA_COPY", 0.1),
        ("parens", ctx, "some S0", "((some S0))", "ALPHA_COPY", 0.1),
        ("double_not", ctx, "some S0", "not not some S0", "IDENTITY_PADDING", 0.1),
        ("duplicate", ctx, "some S0", "(some S0) or (some S0)", "IDENTITY_PADDING", 0.1),
        ("true_and", ctx, "some S0", "(some S0) and (S0=S0)", "IDENTITY_PADDING", 0.1),
        ("true_implies", ctx, "some S0", "none=none implies some S0", "IDENTITY_PADDING", 0.1),
        ("observed_associative_duplicate", "sig S0 {} sig S1 in S0 {}", "some (S1 & S0)",
         "not (not (some (S1 & S0 & S0)))", "IDENTITY_PADDING", 0.1),
        ("observed_typed_intersection", "sig S0 { F0:set S0 } sig S1 in S0 {} sig S2 in S0 {}",
         "no (S1 & (S0.F0))", "not (not (no S1 & (S0.F0 & S0)))", "IDENTITY_PADDING", 0.1),
        ("associative_union", dependent, "some (S0+S1)", "some ((S0+S1)+S0)", "IDENTITY_PADDING", 0.1),
        ("empty_union", ctx, "some S0", "some (S0+none)", "IDENTITY_PADDING", 0.1),
        ("genuine_subset_restriction", dependent, "some S0", "some (S0 & S1)", "COUNTEREXAMPLE", 0.1),
        ("grammar", ctx, "some S0", "no (", "INVALID_PREDICATE", 0.0),
        ("bad_type", ctx, "some S0", "no (S0 + F0)", "TYPE_ERROR", 0.1),
        ("unresolved", ctx, "some S0", "some S1", "TYPE_ERROR", 0.1),
        ("bare_term", ctx, "some S0", "S0", "NOT_FORMULA", 0.0),
        ("escape", ctx, "some S0", "some S0) } fact { no S0 } pred V1 { (some S0", "INVALID_PREDICATE", 0.0),
        ("helper_call", ctx, "some S0", "eqxOriginal[]", "INVALID_PREDICATE", 0.0),
        ("temporal", ctx, "some S0", "eventually some S0", "TEMPORAL_UNSUPPORTED", 0.1),
        ("higher_order", "sig S0 {}", "some S0", "all V0: set S0 | some V0",
         "HIGHER_ORDER_UNSUPPORTED", 0.1),
    ]
    with Verifier(args.classes, args.source_root) as verifier:
        for name, context, source, candidate, status, reward in cases:
            result = verifier.score(context, source, candidate)
            assert (result["status"], result["reward"]) == (status, reward), (name, result)
            assert result["accepted"] == (reward == 1.1), name
            if reward == 1.1:
                assert result["positive_sat"] and result["negative_sat"] and not result["counterexample"], name
                assert result["rewarder_score"] == 1 and result["solver"] == "sat4j", name
            if name == "canonical_difference":
                assert result["canonical_equal"] is False, name
            if name == "counterexample":
                assert result["counterexample"] and result["rewarder_score"] < 1, name
            if name == "higher_order":
                assert result["typed"] and result["correctness_reward"] == 0 and result["rewarder_score"] is None, name
                assert "counterexample" not in result and "solver" not in result, name
            print(json.dumps(dict(case=name, context=context, source=source, candidate=candidate, **result)))


if __name__ == "__main__":
    main()
