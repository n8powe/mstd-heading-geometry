"""Validate visual trial means and reproduce periodic interpolation/FI inputs."""
import _bootstrap
from threadpoolctl import threadpool_limits
from mstd.prepare_neural import main
if __name__=='__main__':
    with threadpool_limits(1):main()
