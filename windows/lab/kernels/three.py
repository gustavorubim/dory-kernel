import subprocess,sys
N=sys.argv[1]; subprocess.run([sys.executable,"lengths.py",*N.split(",")]); subprocess.run([sys.executable,"profp2.py",N,"32","96","256"])
