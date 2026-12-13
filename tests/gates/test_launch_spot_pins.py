"""Gate for docker/launch_spot.sh: the trainer container gets the production pin settings. CPU, no network, no docker.
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_launch_spot_pins.py

The checkpoint library (Team 7 ckpt.check_pins, TSAI 6 Dec) refuses an unset or short tokenizer/dictionary hash only
when V5_PRODUCTION=1 is set in the trainer's own environment; without it the check returns at once. Docker does not
hand host variables to a container, so each one must be passed with -e. If V5_PRODUCTION is not passed, the run
trains and saves with tokenizer_sha "unknown" and dictionary_sha "none" in every manifest, and nothing warns.
`-e NAME` (no value) passes the host's value, so no hash is written into this file."""
import os, re, shlex

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docker", "launch_spot.sh")
PINS = ("V5_PRODUCTION", "TOKENIZER_SHA", "DICTIONARY_SHA")


def trainer_run_args():
    """The words of the `docker run -d --name v5train ...` command, with its backslash continuations joined."""
    text = re.sub(r"\\\n", " ", open(SCRIPT, encoding="utf-8").read())
    lines = [l for l in text.splitlines() if l.lstrip().startswith("docker run") and "--name v5train" in l]
    assert len(lines) == 1, "expected one trainer docker run, found %d" % len(lines)
    return shlex.split(lines[0], comments=True)


def passed_env(args):
    """Variable names given to the container with -e/--env (NAME or NAME=value)."""
    names = []
    for i, a in enumerate(args):
        if a in ("-e", "--env") and i + 1 < len(args):
            names.append(args[i + 1].split("=", 1)[0])
        elif a.startswith("--env="):
            names.append(a[len("--env="):].split("=", 1)[0])
    return names


def test_control_parser_finds_the_existing_settings():
    # Control: the settings the script passed before this change are found, so a miss below is a real miss.
    assert {"V5_CORPUS_V1", "V5_EVENTS_DIR", "V5_SIGTERM_BUDGET_S"} <= set(passed_env(trainer_run_args()))


def test_trainer_gets_the_production_pins():
    missing = [p for p in PINS if p not in passed_env(trainer_run_args())]
    assert not missing, "trainer container does not get %s: check_pins stays off in production" % missing


def test_pins_pass_the_host_value_not_a_literal():
    # A literal (-e TOKENIZER_SHA=...) would pin a hash in this file and drift from the release; pass the name only.
    literal = [a for a in trainer_run_args() if any(a.startswith(p + "=") for p in PINS)]
    assert not literal, literal
