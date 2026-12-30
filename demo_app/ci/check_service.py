"""Pipeline step: check that the package server can be reached.

This is a simulation for the demo. Real pipelines sometimes fail because a server
or the network is down for a moment, and pass when they are run again. When
service.json turns the simulation on, this step fails on the first attempt of a
run and passes on every later attempt, which is how such a failure behaves.
"""
import json
import os
import sys
from pathlib import Path

settings = json.loads((Path(__file__).parent / "service.json").read_text(encoding="utf-8"))
attempt = int(os.environ.get("GITHUB_RUN_ATTEMPT", "1"))

if settings.get("simulate_outage_on_first_attempt") and attempt == 1:
    print("Checking package server packages.internal.example:443 ...")
    print("ConnectionError: HTTPSConnectionPool(host='packages.internal.example', port=443): "
          "Max retries exceeded (Caused by ConnectTimeoutError: connection timed out after 30s)")
    print("Error: the package server could not be reached")
    sys.exit(1)

print("Package server is reachable.")
