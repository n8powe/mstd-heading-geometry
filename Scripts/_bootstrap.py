"""Keep the package relocatable; do not import from the original project."""
import os,sys,tempfile
from pathlib import Path
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'mstd_submission_matplotlib'))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
