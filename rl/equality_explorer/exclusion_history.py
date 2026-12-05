"""Write the empty per-input discovery sets for a new matched search."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_history(schedule, destination):
    keys = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            with schedule.open() as source:
                for line in source:
                    item = json.loads(line)
                    key = item["input_key"]
                    if key in keys:
                        raise ValueError(f"Repeated input in schedule: {key}")
                    keys.add(key)
                    row = dict(id=item["id"], input_key=key, candidates=[], normalized_keys=[], outputs=[])
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
            if not keys:
                raise ValueError("The evaluation schedule is empty")
            output.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_history(args.schedule, args.output)


if __name__ == "__main__":
    main()
