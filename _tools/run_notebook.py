"""Execute a notebook in place using nbclient (nbconvert's CLI is blocked by App Control)."""
import sys

import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=3600, kernel_name="python3",
                        resources={"metadata": {"path": "."}})
client.execute()
nbformat.write(nb, path)
print("executed OK:", path, "| cells:", len(nb.cells))
