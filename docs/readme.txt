Setup (first time)
-----------------------------

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

Single command workflow
-----------------------------
cd to repo root.

.venv/bin/python3 scripts/run_eval.py --sample 50 --request-delay 8 --max-retries 8 && .venv/bin/python3 scripts/analysis.py --results results/results.csv --top-k 50 --output-txt results/analysis.txt


Dataset source
-----------------------------

https://github.com/google-deepmind/xquad/blob/master/xquad.en.json