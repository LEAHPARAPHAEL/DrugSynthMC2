from pathlib import Path
import logging

from dsmc.constants import RESULT_DIR

logger = logging.getLogger(__name__)

def writeline(line:str, name:str):
    if name:
        file_path = Path(RESULT_DIR)/f"{name}.csv"
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if file_path.exists():
            with file_path.open("a") as file:
                file.write(line)
        else:
            with file_path.open("w") as file:
                file.write(line)
    except (OSError, IOError):
        logger.exception("Error writing to file")
