# Source this to run the MPI code LOCALLY (no Docker) using the pip-installed
# Intel MPI runtime that lives inside the project's .venv.
#
#   source scripts/env.sh
#
# Inside the Docker cluster you do NOT need this (OpenMPI is on the system path).
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
if [ -d "$_HERE/.venv" ]; then
    # shellcheck disable=SC1091
    source "$_HERE/.venv/bin/activate"
    export LD_LIBRARY_PATH="$_HERE/.venv/lib:${LD_LIBRARY_PATH:-}"
fi
# single-machine fabric (shared memory) -> no network provider needed
export I_MPI_FABRICS=shm
export FI_PROVIDER=shm
