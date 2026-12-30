"""Recalculate width-pattern, FI-ratio and RDM model/data comparisons and CIs."""
import _bootstrap
from threadpoolctl import threadpool_limits
from mstd.comparisons import main
if __name__=='__main__':
    with threadpool_limits(1):main()
