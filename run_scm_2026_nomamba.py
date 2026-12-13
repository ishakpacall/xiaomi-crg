"""One command: weights -> checks -> nested CV -> test -> optional UQ -> export.
Run from the repository root inside the Python environment described in README.md.
"""
import argparse
from pathlib import Path
import subprocess
import sys

def run(command, log):
    print('\n>>> ' + ' '.join(command),flush=True)
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as stream:
        stream.write('\nCOMMAND: '+' '.join(command)+'\n')
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace',bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    print(line,end='',flush=True);stream.write(line);stream.flush()
                status=proc.wait()
            except KeyboardInterrupt:
                proc.terminate();proc.wait();raise
        if status:
            raise SystemExit(f'Stage failed (exit {status}). See {log}. Fix the reported cause and run the same command again.')

if __name__=='__main__':
    import os
    os.chdir(Path(__file__).resolve().parent)
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--with-uncertainty',action='store_true')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--out',default='')
    args=ap.parse_args()
    out=Path(args.out or ('outputs/scm_2026_nomamba_smoke' if args.smoke else 'outputs/scm_2026_nomamba'))
    py=sys.executable
    # Fail before downloading if the user selected an unavailable GPU environment.
    import torch
    if args.device=='cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable in this active environment. Check CUDA PyTorch; or explicitly run --device cpu.')
    run([py,'prepare_scm_2026.py'],out/'logs/prepare.log')
    run([py,'test_scm_2026.py'],out/'logs/unit_tests.log')
    run([py,'check_scm_2026.py','--device',args.device,'--forward','--report',str(out/'preflight.json')],out/'logs/forward.log')
    common=['--device',args.device,'--jobs',str(args.jobs),'--out',str(out)]
    if args.smoke: common+=['--smoke']
    stages=['train','test']
    if args.with_uncertainty: stages+=['uncertainty-train','uncertainty-test']
    stages+=['export']
    for stage in stages:
        run([py,'scm_2026_nomamba.py',stage,*common],out/'logs'/f'{stage}.log')
    print(f'Completed. CV selection: {out}/recommended_model.json\nTest comparison: {out}/test_summary.csv',flush=True)
