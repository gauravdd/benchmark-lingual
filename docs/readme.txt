Setup (first time)

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt


Quick test (no API calls)

python3 scripts/run_eval.py --mock --sample 5
python3 scripts/analysis.py --results results/results.csv --top-k 20 --output-txt results/analysis.txt


Live run (uses .env GEMINI_API_KEY)

python3 scripts/run_eval.py --sample 40 --request-delay 1.5 --max-retries 8
python3 scripts/analysis.py --results results/results.csv --top-k 20 --output-txt results/analysis.txt


Resume after interruption (example: continue from row_id 200)

python3 scripts/run_eval.py --start-index 200 --sample 40 --request-delay 1.5 --max-retries 8
python3 scripts/analysis.py --results results/results.csv --top-k 20 --output-txt results/analysis.txt


Single command workflow

python3 scripts/run_eval.py --sample 20 --request-delay 8 --max-retries 8 && python3 scripts/analysis.py --results results/results.csv --top-k 20 --output-txt results/analysis.txt


Copy-safe command (recommended)

.venv/bin/python3 scripts/run_eval.py --sample 20 --request-delay 8 --max-retries 8 && .venv/bin/python3 scripts/analysis.py --results results/results.csv --top-k 20 --output-txt results/analysis.txt

Notes

- Run from repo root: /Users/gauravdevdutt/Projects/benchmark-multi-lingual
- Use scripts/run_eval.py and scripts/analysis.py (not top-level run_eval.py or analysis.py)
- If you paste from chat and see "command not found", retype spaces manually (some pasted spaces are non-standard)



Dataset source

https://github.com/google-deepmind/xquad/blob/master/xquad.en.json