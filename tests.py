"""Run provided checks in this project's environment."""
from pathlib import Path
import os, sys, subprocess, argparse, unittest
ROOT=Path(__file__).resolve().parent
if Path(sys.prefix).resolve() != ROOT/'.venv':
    python=ROOT/'.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not python.exists():
        raise SystemExit('Run python setup.py first.')
    raise SystemExit(subprocess.call([str(python),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=ROOT))
sys.path.insert(0,str(ROOT/'tests'))
parser=argparse.ArgumentParser(description=__doc__)
group=parser.add_mutually_exclusive_group()
group.add_argument('--exercise',type=int,choices=range(1,5))
group.add_argument('--infrastructure',action='store_true')
args=parser.parse_args()
loader=unittest.TestLoader()
if args.exercise:
    suite=loader.loadTestsFromName(f'test_exercises.Exercise{args.exercise}')
elif args.infrastructure:
    suite=unittest.TestSuite(loader.discover(str(ROOT/'tests'),pattern=p.name) for p in sorted((ROOT/'tests').glob('test_*.py')) if p.name!='test_exercises.py')
else:
    suite=loader.discover(str(ROOT/'tests'))
result=unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
