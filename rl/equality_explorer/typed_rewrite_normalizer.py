"""Apply a pinned static normalizer and extend it to typed temporal repeat keys."""
import json
from pathlib import Path

from .rewrite_normalizer import RewriteNormalizer


class TypedRewriteNormalizer(RewriteNormalizer):
    def __init__(self, directory, source_root, temporal_directory, timeout=60):
        super().__init__(directory, source_root, timeout)
        manifest = json.loads((Path(temporal_directory) / "build.json").read_text())
        if manifest["profile"] != "bounded-conjunction-carrier-v1-with-temporal-repeat":
            raise ValueError("Expected a temporal repeat normalizer build")
        self.temporal = RewriteNormalizer(temporal_directory, source_root, timeout)

    def _normalize(self, context, formula):
        try:
            return super()._normalize(context, formula)
        except RuntimeError as error:
            # The pinned legacy worker reports the same rejection for a temporal AST
            # and a non-Boolean expression. The second worker positively identifies
            # the resolved temporal formula before its repeat key may be used.
            if not str(error).endswith(": {'error': 'java.lang.IllegalArgumentException: Expected resolved static formula'}"):
                raise
            result = self.temporal.normalize(context, formula)
            if result.get("temporal_repeat") is not True:
                raise
            return result

    def close(self):
        try:
            super().close()
        finally:
            self.temporal.close()
