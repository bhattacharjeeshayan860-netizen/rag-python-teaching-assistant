import sys
import traceback

from cli import main

if __name__ == "__main__":
    sys.argv = ["cli.py", "--serve"]
    try:
        result = main()
        print(f"Result: {result}")
    except Exception:
        traceback.print_exc()
