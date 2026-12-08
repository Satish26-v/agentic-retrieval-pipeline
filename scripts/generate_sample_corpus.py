#!/usr/bin/env python3
"""Generate a synthetic 500-document corpus (JSONL).

The production corpus is 500 support documents. This generator produces
a same-sized synthetic stand-in — device-support articles across a
fixed topic list, deterministically seeded — so ingestion, indexing,
and latency behaviour can be exercised at realistic scale offline.

Usage: python scripts/generate_sample_corpus.py --out sample_corpus.jsonl --count 500
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TOPICS = [
    ("modem restart", "Restarting the modem clears temporary faults. Unplug the power cable, wait 30 seconds, and plug it back in. The modem takes about five minutes to reconnect."),
    ("signal strength", "Signal strength below -65 dBm usually causes buffering. Check the current reading in the account app under Device Health. Weather and obstructions can lower the reading temporarily."),
    ("wi-fi password", "Change the Wi-Fi password from the router settings page. Use at least 12 characters. Every connected device must sign in again afterwards."),
    ("data usage", "The plan includes a fixed amount of priority data each month. Usage is shown in the account app and updates every 24 hours. Speeds may slow during busy hours after the priority amount is used."),
    ("billing cycle", "The billing cycle starts on the activation day. Payment is charged to the card on file on the first day of each cycle. A receipt is emailed after every successful payment."),
    ("firmware update", "Firmware updates install automatically overnight. Do not unplug the modem while the update light is blinking. The modem restarts by itself after an update."),
    ("slow speeds", "Test speeds with a wired ethernet connection before troubleshooting further. A wired result below half the plan speed points to a line problem. Restart the modem and test again."),
    ("device replacement", "A device that does not power on with a working outlet qualifies for a replacement under warranty. Replacements ship within 3 business days. Return the faulty device with the prepaid label."),
    ("service outage", "Check the outage map before troubleshooting equipment. During a confirmed outage, restarts do not restore service. Updates are posted every two hours."),
    ("factory reset", "Hold the reset button for 15 seconds to start a factory reset. A reset erases the custom Wi-Fi name and password. Sign in afterwards with the default network name on the label."),
    ("account login", "Reset a forgotten password from the sign-in page. The reset link expires after 60 minutes. Two-factor authentication can be enabled under Account Security."),
    ("plan change", "Upgrades apply immediately from the account app. Downgrades take effect at the start of the next billing cycle. Plan changes are confirmed by email."),
    ("router placement", "Place the router in a central, elevated spot away from thick walls and metal objects. Keep it out of enclosed cabinets. Placement affects coverage more than any setting."),
    ("connected devices", "The account app lists every device connected to your network. Remove devices you do not recognize. Too many simultaneous streams can slow the connection for everyone."),
    ("parental controls", "Parental controls can pause access for a device on a schedule. Schedules are set per device in the account app. Changes take effect within a few minutes."),
    ("guest network", "The guest network gives visitors internet access without your main password. Enable it in the router settings. Guests cannot see devices on the main network."),
    ("ethernet ports", "The modem has four ethernet ports for wired devices. Wired connections are faster and steadier than Wi-Fi. Use a cable rated Cat5e or better."),
    ("vpn passthrough", "VPN passthrough is enabled by default so work VPNs connect normally. If a VPN fails, restart the modem and try again. Some corporate VPNs need a static route configured by IT."),
    ("bridge mode", "Bridge mode turns off the built-in router so you can use your own. Enable it in advanced settings. In bridge mode the modem handles only the internet connection."),
    ("warranty", "Devices carry a two-year warranty from the activation date. The warranty covers hardware faults, not accidental damage. Keep the receipt for warranty claims."),
]

MODELS = ["Home Gateway", "Connect Pro", "Signal Max", "Home Hub", "Wave Router"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="sample_corpus.jsonl")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for i in range(args.count):
        topic, body = TOPICS[i % len(TOPICS)]
        model = rng.choice(MODELS)
        variant = rng.randint(1, 9)
        title = f"{model}: {topic} (guide {variant})"
        text = f"This guide covers {topic} for the {model}. {body} Applies to firmware line {variant}.x and later."
        rows.append({"id": f"doc-{i + 1:04d}", "title": title, "text": text})

    out = Path(args.out)
    with open(out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} documents to {out}")


if __name__ == "__main__":
    main()
