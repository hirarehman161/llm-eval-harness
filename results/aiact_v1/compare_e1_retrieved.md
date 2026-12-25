# Correctness and engine comparison

## ollama:qwen2.5:3b (temperature 0.0, repeats 1)

- Answerable questions correct: 3/33 (9%, 95% CI 3% to 24%); partial 3, wrong 0, declined although answerable 27
- Unanswerable questions correctly declined: 7/7 (100%, 95% CI 65% to 100%)
- Correct when retrieval found the passage: 3/13 (23%, 95% CI 8% to 50%)
- Correct when retrieval missed it: 0/20 (0%, 95% CI 0% to 16%)
- Grounded (or partly grounded) but wrong: 3 (AIA-102, AIA-106, AIA-304)
- Answers citing a chunk that was never retrieved: 0
- Answers cut off by the token limit: 0

## ollama:llama3.2:3b (temperature 0.0, repeats 1)

- Answerable questions correct: 4/33 (12%, 95% CI 5% to 27%); partial 4, wrong 5, declined although answerable 20
- Unanswerable questions correctly declined: 6/7 (86%, 95% CI 49% to 97%); answered anyway: AIA-507
- Correct when retrieval found the passage: 4/13 (31%, 95% CI 13% to 58%)
- Correct when retrieval missed it: 0/20 (0%, 95% CI 0% to 16%)
- Grounded (or partly grounded) but wrong: 6 (AIA-102, AIA-106, AIA-206, AIA-304, AIA-305, AIA-407)
- Answers citing a chunk that was never retrieved: 0
- Answers cut off by the token limit: 0

## ollama:qwen2.5:3b vs ollama:llama3.2:3b

40 paired questions: both correct 8, only ollama:qwen2.5:3b 2, only ollama:llama3.2:3b 2, neither 28. Exact McNemar p = 1.0.
