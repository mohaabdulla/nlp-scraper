import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nlp_engine.topic_classifier import main


if __name__ == "__main__":
    main()
