# Correctness and engine comparison

## ollama:qwen2.5:3b (temperature 0.7, repeats 5)

- Answerable questions correct: 0/11 (0%, 95% CI 0% to 26%); partial 0, wrong 0, declined although answerable 11
- Unanswerable questions correctly declined: 2/2 (100%, 95% CI 34% to 100%)
- Correct when retrieval found the passage: 0/4 (0%, 95% CI 0% to 49%)
- Correct when retrieval missed it: 0/7 (0%, 95% CI 0% to 35%)
- Grounded (or partly grounded) but wrong: 0
- Answers citing a chunk that was never retrieved: 0
- Answers cut off by the token limit: 0
- Correctness outcome changed between identical runs: 1 of 13 (AIA-401)

## ollama:llama3.2:3b (temperature 0.7, repeats 5)

- Answerable questions correct: 2/11 (18%, 95% CI 5% to 48%); partial 4, wrong 2, declined although answerable 3
- Unanswerable questions correctly declined: 2/2 (100%, 95% CI 34% to 100%)
- Correct when retrieval found the passage: 2/4 (50%, 95% CI 15% to 85%)
- Correct when retrieval missed it: 0/7 (0%, 95% CI 0% to 35%)
- Grounded (or partly grounded) but wrong: 4 (AIA-301, AIA-302, AIA-304, AIA-401)
- Answers citing a chunk that was never retrieved: 1
- Answers cut off by the token limit: 0
- Correctness outcome changed between identical runs: 5 of 13 (AIA-301, AIA-302, AIA-401, AIA-407, AIA-502)

## ollama:qwen2.5:3b vs ollama:llama3.2:3b

13 paired questions: both correct 2, only ollama:qwen2.5:3b 0, only ollama:llama3.2:3b 2, neither 9. Exact McNemar p = 0.5.
