"""Install only the ten A+B checkpoints from the five research archives."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

PACKAGE = "ab-d-20261220"
WEIGHTS = json.loads(Path(__file__).with_name("ab_weights.json").read_bytes())


def install(source, assets):
    dest = assets / PACKAGE
    dest.mkdir(exist_ok=True)
    for name, expected in WEIGHTS.items():
        archive = "main" + name.split("_")[0]
        with tarfile.open(source / (archive + ".tar")) as bundle:
            data = bundle.extractfile(archive + "/" + name).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected checkpoint {name}")
        target = dest / name
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f"Refusing to replace {target}")
        else:
            with target.open("xb") as output:
                output.write(data)
    print(f"Verified {len(WEIGHTS)} A+B checkpoints in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    install(args.source, args.assets)
