# Cross-archive adjudication

Run `PYTHONPATH=.:scripts python scripts/v37_next_native.py` for an offline recount.
Use `--native` only in a clean output directory with the pinned v3.7 build.
The curves give the original online discovery events by slot, wall, SAT and GPU cost.
Each event reports cumulative surviving pairs, inputs and human inputs. Separate timing covers the fresh CPU replay.
Search-seed support counts distinct seed numbers across adapters. Run support counts arm and seed combinations.
Only keys with outside_selection or passed_all_stress_bounds are eligible. Bounded survival alone does not prove a law.
