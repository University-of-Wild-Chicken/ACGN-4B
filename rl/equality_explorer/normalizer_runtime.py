"""Load the combined temporal and conservative normalizer for fresh ACGN v3.6 runs."""


def bind():
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer

    return RewriteNormalizer
