"""Pipeline step: deploy the app. Only a dry run: it checks the settings and stops."""
import json
import sys
from pathlib import Path

ENVIRONMENTS = ("dev", "staging", "production")


class DeployError(Exception):
    pass


def check(config: dict) -> None:
    for key in ("app_name", "environment", "port", "replicas"):
        if key not in config:
            raise DeployError(f"invalid deploy config: missing required setting '{key}'")
    if config["environment"] not in ENVIRONMENTS:
        raise DeployError(
            f"invalid deploy config: environment '{config['environment']}' "
            f"is not one of {', '.join(ENVIRONMENTS)}"
        )
    if not isinstance(config["port"], int) or not 1 <= config["port"] <= 65535:
        raise DeployError(f"invalid deploy config: port '{config['port']}' is not a valid port")
    if not isinstance(config["replicas"], int) or config["replicas"] < 1:
        raise DeployError("invalid deploy config: replicas must be 1 or more")


def main() -> int:
    path = Path(__file__).parent / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        check(config)
    except (DeployError, ValueError) as error:
        print(f"DeployError: {error}")
        print("Deployment failed: demo_app/deploy/config.json was rejected")
        return 1
    print(f"Dry run OK: would deploy {config['app_name']} to {config['environment']} "
          f"on port {config['port']} with {config['replicas']} replicas.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
