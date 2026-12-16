"""Sequential V9 qualification; advance only after both runtime and viewer acceptance."""
from pathlib import Path
import os,subprocess,json,sys
ROOT=Path(__file__).resolve().parents[2]
PYTHON=os.environ.get('ASTRA_PYTHON',str(Path.home()/'.venvs/astra/bin/python'))

def main():
    if os.environ.get('V9_VARIANT'):raise RuntimeError('Unset V9_VARIANT for the canonical pipeline')
    cases=sys.argv[1:] or ['03','08','12']
    for case in cases:
        if case not in ('03','08','12'):raise ValueError('Unknown case')
        home=ROOT/'v9/cases'/case
        if case!='03':
            previous='03' if case=='08' else '08'
            report=ROOT/'v9/cases'/previous/'acceptance.json'
            if not report.exists() or not json.loads(report.read_text())['passed']:
                raise RuntimeError(f'CMR {previous} must pass runtime and viewer qualification first')
            delivery=ROOT/'v9/cases'/previous/'delivery.json'
            if not delivery.exists() or not json.loads(delivery.read_text()).get('passed'):
                raise RuntimeError(f'CMR {previous} must finish browser and archive checks first')
        env=dict(os.environ,CMR_CASE=case,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        def run(args,check=True):subprocess.run(args,cwd=ROOT,env=env,check=check)
        run(['bash','v9/build.sh',case])
        run([PYTHON,'v9/src/qualification_context.py','--write'])
        for stage in ('review','silhouette'):run([PYTHON,f'v9/src/{stage}.py'])
        # Native Slang uses GPU0; numerical runs and baseline timing use GPU1.
        # Always join the viewer before the production benchmark uses GPU0.
        with (home/'viewer.log').open('w') as log:
            viewer=subprocess.Popen(['bash','v9/runtime.sh','-u','v9/src/viewer_check.py'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                run(['bash','v9/runtime.sh','-u','v9/src/validate.py','--baseline','--device','cuda:1'],check=False)
                run(['bash','v9/runtime.sh','-u','v9/src/validate.py','--device','cuda:1'])
            finally:
                viewer_code=viewer.wait()
            if viewer_code:raise subprocess.CalledProcessError(viewer_code,viewer.args)
        run([PYTHON,'v9/src/finish.py','--publish'])
if __name__=='__main__':main()
