from pathlib import Path
import logging

from dsmc.constants import RESULT_DIR

logger = logging.getLogger(__name__)

def writeline(line:str, name:str):
    if not name:
        return
    file_path = Path(RESULT_DIR)/f"{name}.csv"
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        # "a" creates the file when missing; the old exists()-then-"w" dance
        # let two processes creating the same file truncate each other.
        with file_path.open("a") as file:
            file.write(line)
    except (OSError, IOError):
        logger.exception("Error writing to file")
