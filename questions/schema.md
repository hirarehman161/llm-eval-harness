# Question set format

JSON. One file per question set, versioned in its filename, so an old set can
be re-run against a new build and the comparison means something.

```json
{
  "schema_version": 1,
  "name": "fixtures.v1",
  "version": 1,
  "corpus": "tests/fixtures/corpus",
  "description": "what this set is for",
  "questions": [
    {
      "id": "FX-001",
      "question": "How long must technical documentation be retained?",
      "gold_contains": ["retained for ten years after the system is placed on the market"],
      "gold_chunk_ids": [],
      "tags": ["lookup", "retention"],
      "notes": "why this question is in the set"
    }
  ]
}
```

## Fields

| field | required | what it does |
| --- | --- | --- |
| `id` | yes | unique within the file. Used in every report |
| `question` | yes | asked verbatim |
| `gold_contains` | no | phrases from the passage a correct answer must come from |
| `gold_chunk_ids` | no | explicit chunk ids, resolved if they still exist |
| `tags` | no | free-form, for slicing results |
| `notes` | no | why the question exists. Worth writing: six months later it is the only record of what a question was meant to catch |

## The answer key is written as text, not as ids

A question names its passage by quoting a distinctive phrase from it. The
chunk ids are resolved at run time.

The obvious alternative is to write the gold chunk id into the question set,
and it breaks on the first change to the chunk size, because chunk ids are
content hashes. The key then either fails everywhere at once or, worse, matches
a different passage and carries on scoring.

With phrases, re-chunking the corpus leaves the key working. A phrase that
stops matching, or starts matching a dozen chunks, is reported as a broken key
and the question is marked unscored rather than silently passed.

## A question with no key

Leave `gold_contains` empty. Retrieval is reported as unscored for that
question, which is the honest reading, and the answer is still checked for
grounding. That is how an out-of-corpus question works: there is no right
passage, and the only correct behaviour is to decline to answer.

## Writing a set that is worth running

- A set where everything passes is a weak set, not a strong system.
- Put near-duplicates in. Two deadlines in one article is where a system
  returns the wrong one and still sounds certain.
- Put the exception next to the rule. Answering the rule while missing the
  exception is grounded, cited, and wrong.
- Put in questions phrased in nobody's words but the user's. That is what a
  real question looks like, and it is where lexical retrieval fails.
- Put in at least one question the corpus cannot answer.
