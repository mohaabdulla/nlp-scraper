import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")

from nlp_engine.nlp_enriched_news import main


if __name__ == "__main__":
    main()
