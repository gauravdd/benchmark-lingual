Setup (first time)

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt


Quick test (no API calls)

python3 scripts/run_eval.py --mock --sample 5
python3 scripts/analysis.py --results results/results.csv --top-k 20


Live run (uses .env GEMINI_API_KEY)

python3 scripts/run_eval.py --sample 40 --request-delay 1.5 --max-retries 8
python3 scripts/analysis.py --results results/results.csv --top-k 20


Resume after interruption (example: continue from row_id 200)

python3 scripts/run_eval.py --start-index 200 --sample 40 --request-delay 1.5 --max-retries 8
python3 scripts/analysis.py --results results/results.csv --top-k 20


Single command workflow

python3 scripts/run_eval.py --sample 40 --request-delay 1.5 --max-retries 8 && python3 scripts/analysis.py --results results/results.csv --top-k 20


Dataset source

https://github.com/google-deepmind/xquad/blob/master/xquad.en.json