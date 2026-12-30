"""Start a training run.

Run from the game directory:

    .venv/bin/python -m ml train imitation --run copy_the_teacher
    .venv/bin/python -m ml train selfplay --run from_scratch
    .venv/bin/python -m ml train selfplay --run from_teacher --init ml/runs/copy_the_teacher/best.pt
    .venv/bin/python -m ml train all_seats --run all --model NAME
    .venv/bin/python -m ml train selfplay --help

Every setting of a trainer is available as an option; ``--help`` lists them
with their defaults. ``--init`` takes "random" or the path of a checkpoint to
continue from.
"""

import argparse
import json
from dataclasses import fields

from ml.models import DEFAULT_MODEL, MODELS
from ml.training.all_seats import AllSeatsSettings, train_all_seats
from ml.training.imitation import ImitationSettings, train_imitation
from ml.training.runlog import RUNS_DIRECTORY
from ml.training.selfplay import SelfPlaySettings, train_selfplay


# name -> (settings class, function that runs it)
TRAINERS = {
    "imitation": (ImitationSettings, train_imitation),
    "selfplay": (SelfPlaySettings, train_selfplay),
    "all_seats": (AllSeatsSettings, train_all_seats),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="trainer", required=True)
    for name, (settings_class, _) in TRAINERS.items():
        command = commands.add_parser(name)
        command.add_argument("--run", required=True, help="Name of the folder in ml/runs/ to write to")
        command.add_argument("--init", default="random", help='"random" (the default) or the path of a checkpoint')
        if name == "all_seats":
            command.add_argument("--model", help="A folder in ml/networks/, used with --init random")
        else:
            command.add_argument(
                "--model", default=DEFAULT_MODEL, choices=sorted(MODELS), help="Used with --init random"
            )
        command.add_argument("--overwrite", action="store_true", help="Replace an existing run of the same name")
        if name != "imitation":
            command.add_argument(
                "--resume",
                action="store_true",
                help="Carry on an existing run from its latest.pt, with the settings it was started with",
            )
            command.add_argument(
                "--stop-after",
                type=int,
                metavar="N",
                help="End this process after N rounds (then continue with --resume in a fresh one)",
            )

        settings = command.add_argument_group("settings")
        for setting in fields(settings_class):
            option = "--" + setting.name.replace("_", "-")
            if isinstance(setting.default, tuple):
                # A list of names, or of numbers (``players``).
                kind = type(setting.default[0]) if setting.default else str
                shown = "default: " + " ".join(map(str, setting.default))
                metavar = "N" if kind is int else "NAME"
                settings.add_argument(option, nargs="+", type=kind, default=list(setting.default), metavar=metavar, help=shown)
            elif isinstance(setting.default, bool):
                shown = f"yes or no; default: {'yes' if setting.default else 'no'}"
                settings.add_argument(option, type=yes_or_no, default=setting.default, metavar="YES/NO", help=shown)
            else:
                shown = f"default: {setting.default}"
                settings.add_argument(option, type=type(setting.default), default=setting.default, metavar="N", help=shown)
    return parser.parse_args()


def yes_or_no(text: str) -> bool:
    if text.lower() in ("yes", "true", "1", "on"):
        return True
    if text.lower() in ("no", "false", "0", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected yes or no, got '{text}'")


def main() -> None:
    args = parse_args()
    settings_class, run_trainer = TRAINERS[args.trainer]
    extra = {}
    if getattr(args, "resume", False):
        # A resumed run keeps the settings it was started with; options on the command line are ignored.
        # A setting added after the run started takes its default, which is how the run behaved.
        stored = json.loads((RUNS_DIRECTORY / args.run / "settings.json").read_text())
        settings = settings_class(
            **{
                setting.name: tuple(stored[setting.name]) if isinstance(setting.default, tuple) else stored[setting.name]
                for setting in fields(settings_class)
                if setting.name in stored
            }
        )
        extra["resume"] = True
    else:
        settings = settings_class(
            **{
                setting.name: tuple(value) if isinstance(value := getattr(args, setting.name), list) else value
                for setting in fields(settings_class)
            }
        )
    if getattr(args, "stop_after", None):
        extra["stop_after"] = args.stop_after
    run_trainer(args.run, settings, init=args.init, model_name=args.model, overwrite=args.overwrite, **extra)


if __name__ == "__main__":
    main()
