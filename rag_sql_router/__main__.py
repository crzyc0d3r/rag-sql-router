"""Allow ``python -m rag_sql_router ...``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
