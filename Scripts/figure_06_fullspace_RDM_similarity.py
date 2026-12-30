"""Regenerate Figure 06; numerical results go to results/."""
import _bootstrap
from threadpoolctl import threadpool_limits
from mstd.figures import run
if __name__=="__main__":
    with threadpool_limits(1):run("06")
