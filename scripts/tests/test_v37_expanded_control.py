"""Coverage tests for the held-out symbolic control using synthetic menus."""

from unittest import TestCase
from unittest.mock import patch
from v37_expanded_control import check_schedule, generated_paths, expert


class ExpandedControlTests(TestCase):
    def setUp(self):
        self.row = dict(input_key="test", context="sig S0 {}", source="some S0")
        self.menu = dict(uniform32=["fallback-one", "fallback-two"], keys={})

    def test_every_enqueued_text_including_overlength_and_unvisited_is_retained(self):
        def expand(context, source):
            return [(f"{source}/{i}", "example") for i in range(8)]

        def submit(text, rule, parent, seed, slot):
            return dict(
                candidate=text,
                rule=rule,
                parent=parent,
                seed=seed,
                slot=slot,
                status="collapsed" if seed is None else "verified",
            )

        with patch.object(expert, "expansions", expand), patch.object(
            expert, "proposal_candidates", lambda text, limit: [text + "/ordinary"]
        ):
            history = expert.explore(
                self.row, self.menu, [], lambda text: not text.endswith("/0"), submit
            )
            inventory = generated_paths(self.row, self.menu, history)
            self.assertIn("some S0/0", inventory)
            self.assertIn("fallback-two", inventory)
            self.assertEqual(1, sum(d["seed"] is None for d in history))
            for d in history:
                if d["status"] == "verified":
                    self.assertIn(d["candidate"] + "/ordinary", inventory)
                    self.assertIn(d["candidate"] + "/0", inventory)

    def test_unpromoted_root_does_not_expand(self):
        with patch.object(expert, "expansions", return_value=[("one S0", "case")]) as expand:
            paths = generated_paths(
                self.row,
                self.menu,
                [dict(candidate="one S0", rule="case", parent="some S0", status="rejected")],
            )
            expand.assert_called_once()
            self.assertEqual(set(paths), {"one S0"})

    def test_replay_rejects_missing_unscored_key(self):
        with patch.object(expert, "expansions", return_value=[("one S0", "case")]):
            with self.assertRaisesRegex(ValueError, "Incomplete proposal"):
                check_schedule(self.row, self.menu, [], [])

    def test_replay_retains_untyped_without_claiming_a_normalization(self):
        with patch.object(expert, "expansions", return_value=[("one S0", "case")]):
            paths = generated_paths(self.row, self.menu, [])
            item = dict(
                input_key="test",
                candidate="one S0",
                fits=False,
                attempted=False,
                status="unscored",
                normalized_candidate=None,
                untyped_status="TYPE_ERROR",
                unresolved_obligations=[],
                root=True,
                paths=paths["one S0"],
            )
            check_schedule(self.row, self.menu, [], [item])
            with self.assertRaisesRegex(ValueError, "Missing or altered"):
                check_schedule(self.row, self.menu, [], [dict(item, untyped_status="TIMEOUT")])

    def test_unresolved_key_counts_only_for_coverage(self):
        with patch.object(expert, "expansions", return_value=[("one S0", "case")]):
            paths = generated_paths(self.row, self.menu, [])
            item = dict(
                input_key="test",
                candidate="one S0",
                fits=False,
                root=True,
                status="unscored",
                attempted=False,
                paths=paths["one S0"],
                unresolved_obligations=["pending"],
                candidate_ast_sha256="raw",
                normalized_candidate="kept",
            )
            check_schedule(self.row, self.menu, [], [item])
            hit = dict(
                candidate="one S0",
                parent="some S0",
                rule="case",
                seed=expert.SEEDS[0],
                slot=1,
                status="verified",
            )
            with patch(
                "v37_expanded_control.generated_paths", return_value=paths
            ), self.assertRaisesRegex(ValueError, "Missing or altered"):
                check_schedule(
                    self.row,
                    self.menu,
                    [hit],
                    [dict(item, status="verified", attempted=True, fits=True)],
                )
