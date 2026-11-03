# The corpus

Nothing in this folder except `sources.json` is committed. The corpus text is
fetched, not stored.

```bash
python scripts/fetch_corpus.py          # fetch, convert to text, verify
python scripts/fetch_corpus.py --check  # verify what is already on disk
python scripts/fetch_corpus.py --pin    # write the fetched checksums back
```

## Why it is not committed

Provenance. A document in a repository is a document somebody pasted in once.
A URL plus a checksum is a document you can re-derive and check. For a harness
whose whole subject is whether an answer is supported by its source, the source
has to be traceable to its publisher.

Several GitHub repositories carry copies of the EU AI Act text. None is used
here, for the same reason.

## Pinning

`sources.json` ships with `"sha256": null`. The first fetch prints the
checksum it got; read it, confirm the document is the one you wanted, then run
`--pin` or paste it in by hand. After that the script verifies instead of
trusting, and a change at the source becomes a failed fetch rather than a
quietly different set of results.

## When the fetch fails

EUR-Lex renders asynchronously and answers `HTTP 202` with no document body
while it does, returning a small holding page instead. A network that blocks
the host returns the same shape, so the two cannot be told apart from here.
Either way the script refuses to write the file: an empty corpus produces a run
full of abstentions that reads like a model problem and is not one.

If it keeps failing, open the document in a browser, save the HTML into
`corpus/raw/<id>.html`, and run `--check`.

## Licence

Reuse of Commission documents is governed by Decision 2011/833/EU. The text is
not redistributed here; it is fetched at build time by the person running it.
