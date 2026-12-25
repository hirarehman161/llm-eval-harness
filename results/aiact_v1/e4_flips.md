# Do grounding checks notice a flipped meaning?

Lexical threshold 0.55. Each cell: flips caught (or, for the control row, false alarms), count and rate with a Wilson 95% interval.

| edit | judge:llama3.2:3b | judge:qwen2.5:3b | lexical |
| --- | --- | --- | --- |
| control (false alarm) | 13/33 (39%, 25% to 56%) | 2/31 (6%, 2% to 21%) | 0/33 (0%, 0% to 10%) |
| modal_weaken | 11/19 (58%, 36% to 77%) | 4/17 (24%, 10% to 47%) | 0/19 (0%, 0% to 17%) |
| negation_add | 19/19 (100%, 83% to 100%) | 16/18 (89%, 67% to 97%) | 0/19 (0%, 0% to 17%) |
| negation_drop | 5/7 (71%, 36% to 92%) | 4/5 (80%, 38% to 96%) | 0/7 (0%, 0% to 35%) |
| quantity_change | 8/8 (100%, 68% to 100%) | 7/8 (88%, 53% to 98%) | 0/8 (0%, 0% to 32%) |
| actor_swap | 2/8 (25%, 7% to 59%) | 4/8 (50%, 22% to 78%) | 0/8 (0%, 0% to 32%) |

- judge:llama3.2:3b: all flips caught 45/61; kappa against the constructed labels 0.3367 (fair); unparsed verdicts 0
- judge:qwen2.5:3b: all flips caught 35/56; kappa against the constructed labels 0.493 (moderate); unparsed verdicts 7
- lexical: all flips caught 0/61; kappa against the constructed labels 0.0 (poor); unparsed verdicts 0
