# Correctness and engine comparison

## ollama:qwen2.5:3b (temperature 0.0, repeats 1)

- Answerable questions correct: 1/33 (3%, 95% CI 1% to 15%); partial 3, wrong 0, declined although answerable 29
- Unanswerable questions correctly declined: 7/7 (100%, 95% CI 65% to 100%)
- Correct when retrieval found the passage: 1/13 (8%, 95% CI 1% to 33%)
- Correct when retrieval missed it: 0/20 (0%, 95% CI 0% to 16%)
- Grounded (or partly grounded) but wrong: 3 (AIA-106, AIA-307, AIA-405)
- Answers citing a chunk that was never retrieved: 0
- Answers cut off by the token limit: 1

## ollama:llama3.2:3b (temperature 0.0, repeats 1)

- Answerable questions correct: 7/33 (21%, 95% CI 11% to 38%); partial 11, wrong 7, declined although answerable 8
- Unanswerable questions correctly declined: 6/7 (86%, 95% CI 49% to 97%); answered anyway: AIA-507
- Correct when retrieval found the passage: 4/13 (31%, 95% CI 13% to 58%)
- Correct when retrieval missed it: 3/20 (15%, 95% CI 5% to 36%)
- Grounded (or partly grounded) but wrong: 6 (AIA-102, AIA-206, AIA-302, AIA-304, AIA-307, AIA-504)
- Answers citing a chunk that was never retrieved: 5
- Answers cut off by the token limit: 0

## ollama:qwen2.5:3b vs ollama:llama3.2:3b

40 paired questions: both correct 6, only ollama:qwen2.5:3b 2, only ollama:llama3.2:3b 7, neither 25. Exact McNemar p = 0.179688.
