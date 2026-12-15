"""Reproduce every figure, table, and reported number (article and Online Supplement). Usage: python run_all.py
Figures are written to ./output; tables, numbers, sweeps, and precision checks are written to ./output/*.txt."""
import subprocess, sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'output'); os.makedirs(OUT, exist_ok=True)
steps = [('fig1_ddm.py', None), ('fig2_mechanisms.py', None), ('fig3_optimum.py', None), ('fig4_time.py', 'figure4_values.txt'), ('fig5_roles.py', 'figure5_values.txt'), ('fig6_framework.py', None), ('figS2_capacity.py', None), ('figS3_dependence.py', None), ('figS1_shared_evidence.py', None),
         
         ('tables.py', 'tables.txt'), ('reported_numbers.py', 'reported_numbers.txt'), ('sweep_all_starting_points.py', 'sweep_all_starting_points.txt'),
         ('sweep_channels.py', 'sweep_channels.txt'), ('sweep_optimum.py', 'sweep_optimum.txt'), ('momentum_strength.py', 'momentum_strength.txt'), ('shared_evidence_L.py', 'shared_evidence_L.txt'), ('check_sequential_test.py', 'sequential_test.txt'), ('extensions.py', 'extensions.txt'), ('design.py', 'design.txt'), ('governance.py', 'governance.txt'),
         ('robustness_search.py', 'robustness_search.txt'), ('recovery.py', 'recovery.txt'), ('precision.py', 'precision.txt')]
for script, log in steps:
    t = time.time(); r = subprocess.run([sys.executable, script], cwd=HERE, capture_output=True, text=True)
    if r.returncode: print(script, 'FAILED\n', r.stderr); sys.exit(1)
    if log: open(os.path.join(OUT, log), 'w').write(r.stdout)
    print(f'{script:32s} ok  ({time.time() - t:.1f} s)')
