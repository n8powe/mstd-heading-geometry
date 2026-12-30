"""Regenerate main Figures1–8 and ICA controls from supplied fits; no retraining."""
import _bootstrap
import subprocess,sys,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
files=['prepare_neural_responses', 'figure_01_framework', 'figure_02_MSTd_tuning_and_centroid', 'figure_03_macaque_heading_statistics', 'figure_04_flow_MT_MST', 'figure_05_forward_backward_statistics', 'figure_06_fullspace_RDM_similarity', 'figure_07_three_model_tuning', 'figure_08_toy_manifolds', 'supplement_ICA_ReLU', 'supplement_ICA_signed','compare_models_to_data','audit_toy_run_selection']
if __name__=='__main__':
    (HERE.parent/'results').mkdir(exist_ok=True)
    log=[]
    for name in files:
        start=time.monotonic();print('RUN',name,flush=True)
        result=subprocess.run([sys.executable,str(HERE/(name+'.py'))],check=False)
        log.append(dict(script=name+'.py',returncode=result.returncode,seconds=time.monotonic()-start))
        (HERE.parent/'results'/'RUN_LOG.json').write_text(json.dumps(log,indent=2))
        if result.returncode:raise SystemExit(result.returncode)
    print('All main figures and ICA controls regenerated.',flush=True)
