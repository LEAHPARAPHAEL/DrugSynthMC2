"""Entry point of the active-learning campaign: python -m main.run_campaign --config configs/campaign.yml

Everything is set in the config file (sections `campaign`, `surrogate`, `oracle`, the search keys; see configs/default.yml).
A killed campaign resumes from its `state.json` when started again with the same file.
"""

import argparse
import logging
import os
import sys

from campaign.driver import Campaign
from search.base import setup_process
from settings.config import Config

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [PID %(process)d] %(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, metavar="FILE",
                        help="YAML config file (a path, or a file name of configs/); without it the defaults apply")
    args = parser.parse_args()
    config = Config.from_yaml(args.config) if args.config else Config()
    state_dir = config.run_path(config.campaign.state_dir)
    os.makedirs(state_dir, exist_ok=True)
    log_file = logging.FileHandler(os.path.join(state_dir, f"{config.run_name}.log"))     # one log per run name, appended on resume
    log_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [PID %(process)d] %(message)s"))
    logging.getLogger().addHandler(log_file)
    setup_process(config)
    logger.info(config.describe())
    rows = Campaign(config).run()
    logger.info("Campaign finished: %d rounds reported in %s/report.md", len(rows), state_dir)


if __name__ == "__main__":
    main()
