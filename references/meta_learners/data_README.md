# Hillstrom campaign data

Kevin Hillstrom's 2008 MineThatData challenge describes approximately 64,000
customers randomly assigned to men's email, women's email, or no email, followed
for two weeks. The primary workshop comparison is assignment to men's email versus
no email; it is an intention-to-treat comparison. The within-comparison probability
0.5 is an idealized equal-allocation analysis assumption, not a verified exact
conditional allocation probability.

The publisher download returned HTTP 502 during acquisition. The user approved a
reviewed third-party mirror, pinned to revision
`0b9b1787a33a0f67bd66dda6910b08fa67c1564d`; its original bytes could not be
compared with the unavailable publisher file. The manifest records the publisher
URL, revision-pinned retrieval URL, retrieval date of 2026-12-22, schema,
categories, and SHA-256
`27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2`.
The reviewed file has 64,000 rows: 21,307 men's email, 21,306 no email,
and 21,387 women's email. Run `python -m src.meta_learners.data --download`
to restore the cache from the pinned URL; the download must match the accepted
checksum. A mismatch requires a fresh source review. The raw cache is ignored
and notebook execution never downloads it.

The challenge invites analysis but a blanket commercial redistribution license
has not been verified. Do not redistribute the cache or assume a package license
governs the publisher's data. Do not silently substitute another source.

Baseline columns are `recency`, `history`, `mens`, `womens`, `zip_code`, `newbie`,
and `channel`. `history_segment` is a redundant historical-spend grouping used
only in a declared sensitivity. `segment` denotes assigned treatment; `visit`,
`conversion`, and `spend` are post-assignment outcomes and are not baseline
features. `mens` and `womens` represent past merchandise purchases, not gender.
`spend` includes zero values and is measured in dollars. Conversion is binary and
its relation to positive spend is audited rather than assumed.

Row IDs combine the accepted source checksum with the zero-based raw row number;
they are not publisher customer identifiers. Outer splits are stratified on
assignment, 60/20/20 with seed 42; no row is dropped as a duplicate merely because
baseline features repeat. Missing outcomes are not interpreted as zero.
