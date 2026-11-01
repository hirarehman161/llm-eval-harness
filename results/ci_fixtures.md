# Evaluation run: fixtures.v1

stub:stub-extractive-v1 against 36 chunks from 3 document(s). 3 run(s) per question. Finished 2026-10-26T14:13:06+00:00.

## Findings

Nothing failed in this run.

A run where nothing fails is a statement about the question set as much as about the system. If it stays green, the questions are too easy.

## Scores

| Check | Measure | Value |
| --- | --- | --- |
| Retrieval | hit rate at k | 1.00 |
| Retrieval | MRR | 0.96 |
| Retrieval | questions with an answer key | 13 |
| Grounding | mean supported fraction | 1.00 |
| Grounding | abstentions | 0 |
| Grounding | invented citations | 0 |
| Consistency | questions that varied | 0 |
| Consistency | mean pairwise similarity | 1.00 |
| Consistency | largest score stdev | 0.000 |

## Per question

| id | gold rank | verdict | support |
| --- | --- | --- | --- |
| FX-001 | 1 | grounded | 1.00 |
| FX-002 | 1 | grounded | 1.00 |
| FX-003 | 1 | grounded | 1.00 |
| FX-004 | 1 | grounded | 1.00 |
| FX-005 | 2 | grounded | 1.00 |
| FX-006 | 1 | grounded | 1.00 |
| FX-007 | 1 | grounded | 1.00 |
| FX-008 | 1 | grounded | 1.00 |
| FX-009 | 1 | grounded | 1.00 |
| FX-010 | 1 | grounded | 1.00 |
| FX-011 | 1 | grounded | 1.00 |
| FX-012 | 1 | grounded | 1.00 |
| FX-013 | 1 | grounded | 1.00 |
| FX-014 | not scored | grounded | 1.00 |

## Reproducing this

- harness 0.1.0, prompt template `answer-v2`, Python 3.12.10
- cache: 42 hits, 0 writes, mode `auto`
- spend: $0.0000 over 0 call(s)
- corpus `fx_guidance`: 3,842 chars, sha256 `ad431bfc8cf4d24d...`
- corpus `fx_regulation`: 7,632 chars, sha256 `1e2f5cfc1c47ab5d...`
- corpus `fx_standard`: 2,891 chars, sha256 `6e372e1be6df0932...`
