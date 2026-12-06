"""Instrument actual SAT4J solves and Alloy commands in every search JVM, including subprocess fallbacks."""
from contextlib import contextmanager
import os
from pathlib import Path
import struct
import subprocess
from unittest.mock import patch

SOURCE = Path(__file__).with_name("instrumentation")
EXPORT = "java.base/jdk.internal.org.objectweb.asm=ALL-UNNAMED"
FIELDS = ("sat_calls", "alloy_commands", "rewarder_sat_calls", "rewarder_alloy_commands")


def snapshot(directory):
    total = [0] * len(FIELDS)
    for path in directory.glob("*.bin"):
        counts = struct.unpack(">4q", path.read_bytes())
        total = [a + b for a, b in zip(total, counts, strict=True)]
    return dict(zip(FIELDS, total, strict=True))


@contextmanager
def meter(scratch, release):
    scratch = Path(scratch)
    classes = scratch / "agent"
    classes.mkdir()
    jar = scratch / "meter.jar"
    manifest = scratch / "MANIFEST.MF"
    manifest.write_text("Manifest-Version: 1.0\nPremain-Class: frontier.SatCounter\n\n")
    libs = str(release / "lib" / "*")
    subprocess.run(["javac", "--add-exports", EXPORT, "-proc:none", "-cp", libs, "-d", str(classes),
                    str(SOURCE / "SatCounter.java"), str(SOURCE / "CounterProbe.java")], check=True)
    subprocess.run(["jar", "--create", "--file", str(jar), "--manifest", str(manifest),
                    "-C", str(classes), "."], check=True)
    observations = scratch / "observations"
    observations.mkdir()

    def options(path):
        return (os.environ.get("JAVA_TOOL_OPTIONS", "") +
                f' --add-exports={EXPORT} "-javaagent:{jar}={path}"').strip()

    for name in ("backend", "alloy"):
        directory = scratch / name
        directory.mkdir()
        subprocess.run(["java", "-cp", os.pathsep.join((str(classes), libs)), "frontier.CounterProbe", name],
                       env={**os.environ, "JAVA_TOOL_OPTIONS": options(directory)},
                       check=True, capture_output=True)
        counts = snapshot(directory)
        if ((name == "backend" and (counts["sat_calls"], counts["alloy_commands"]) != (1, 0)) or
                (name == "alloy" and (counts["sat_calls"] < 1 or counts["alloy_commands"] != 1))):
            raise ValueError(f"SAT meter failed known {name} probe: {counts}")
    with patch.dict(os.environ, {"JAVA_TOOL_OPTIONS": options(observations)}):
        yield lambda: snapshot(observations)
