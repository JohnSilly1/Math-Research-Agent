# Memory benchmark v0.5.0

- Records: 10000
- Batch size: 500
- Embedding dimensions: 384
- NumPy acceleration: true
- Insert throughput: 2866.051 records/s
- Insert total: 3489.121 ms
- Candidate limit: 500
- Search median: 64.169 ms
- Search p95: 67.080 ms
- Search max: 77.686 ms
- SQLite size: 47226880 bytes

This is SQL prefilter plus exact cosine over at most `candidate_limit` rows. It is not an ANN benchmark and does not establish recall quality at 100K+ records.
