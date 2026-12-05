"""Conservative repeat keys for Alloy's unskolemizable normalization obligations."""
import re

from .rewrite_normalizer import RewriteNormalizer
from .typed_rewrite_normalizer import TypedRewriteNormalizer
from .train_mined import BlindRewarder


DIAGNOSTIC = ("Analysis cannot be performed since it requires higher-order "
              "quantification that could not be skolemized.")
ERROR_MESSAGE = re.compile(r"Type error at line [1-9][0-9]* column [1-9][0-9]*:\\n"
                           + re.escape(DIAGNOSTIC))


class ConservativeNormalizer(TypedRewriteNormalizer):
    def __init__(self, directory, source_root, temporal_directory, static_fallback_directory, timeout=60):
        super().__init__(directory, source_root, temporal_directory, timeout)
        self.conservative = RewriteNormalizer(static_fallback_directory, source_root, timeout)

    def _normalize(self, context, formula):
        try:
            return super()._normalize(context, formula)
        except RuntimeError as error:
            prefix = f"Cannot normalize resolved formula {formula!r} in {context!r}: {{'error': '"
            detail = str(error)
            if not detail.startswith(prefix) or not detail.endswith("'}") or not ERROR_MESSAGE.fullmatch(detail[len(prefix):-2]):
                raise
            result = self.conservative.normalize(context, formula)
            if result.get("temporal_repeat") or not result.get("unresolved_obligations"):
                raise
            return result

    def close(self):
        try:
            super().close()
        finally:
            self.conservative.close()


class ConservativeRewarder(BlindRewarder):
    def score(self, record, candidate, verdict, amount):
        unresolved = []
        if verdict["typed"]:
            norm = self.normalizer.normalize(record.row["context"], candidate)
            unresolved = norm.get("unresolved_obligations", [])
        score = super().score(record, candidate, verdict, 0. if unresolved else amount)
        if unresolved:
            score["unresolved_normalization"] = unresolved
            if score["novelty_decision"] == "first_normalized_nonteacher":
                self.discoveries.remove((record.input_key, score["normalized_candidate_sha256"]))
                score["novelty_decision"] = "unresolved_normalization"
        return score
