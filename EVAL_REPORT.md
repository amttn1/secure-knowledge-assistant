# Evaluation report

Scored the 35 answerable questions in `eval/golden.json` (Parts A, B and C). Hit@5 calls `search()` for the key's team and checks that an acceptable document and section is in the top 5. Answer accuracy calls `POST /ask` and requires every expected fact in the answer plus at least one acceptable citation. A 503 was retried once. Any remaining HTTP or network error is a failed call, not a refusal.

| Metric | Result |
| --- | --- |
| Hit@5 | 35/35 (100%) |
| Answer accuracy | 22/35 (62.9%) |
| Failed calls | 5 (Q6, Q11, Q20, Q28, Q35) |

| # | Hit@5 | Answer |
| --- | --- | --- |
| 1 | yes | correct |
| 2 | yes | fact missing |
| 3 | yes | correct |
| 4 | yes | correct |
| 5 | yes | fact missing |
| 6 | yes | failed call: Error |
| 7 | yes | fact missing |
| 8 | yes | correct |
| 9 | yes | correct |
| 10 | yes | correct |
| 11 | yes | failed call: Unavailable |
| 12 | yes | correct |
| 13 | yes | correct |
| 14 | yes | correct |
| 15 | yes | correct |
| 16 | yes | fact missing |
| 17 | yes | correct |
| 18 | yes | correct |
| 19 | yes | correct |
| 20 | yes | failed call: Error |
| 21 | yes | correct |
| 22 | yes | citation |
| 23 | yes | correct |
| 24 | yes | fact missing |
| 25 | yes | correct |
| 26 | yes | correct |
| 27 | yes | fact missing, citation |
| 28 | yes | failed call: Error |
| 29 | yes | correct |
| 30 | yes | correct |
| 31 | yes | correct |
| 32 | yes | correct |
| 33 | yes | citation |
| 34 | yes | correct |
| 35 | yes | failed call: Error |

Per-question detail is in `eval/results.json`.

## Failure examples

**Q22. Where is the assembly point at the Pune office?** The answer named the garden opposite the main entrance, which is the right fact, but the returned citation was Employee Handbook section 22.2 Pune Office. The model wrote `[Employee Handbook 2026, Section: 10.3 Assembly Points]`. That section text does not match the heading `10.3 Assembly Points`, so the matcher rejected it and the fallback kept the top reranked chunk, the Pune office guide, which also mentions the garden.

**Q33. How long do I have to report a lost laptop, and how long to report an accident?** The answer gave both deadlines (1 hour and 24 hours) and cited Employee Handbook 26.3 Security and Safety for both. That FAQ restates the two rules, and it ranked above sections 11.3 and 10.6. The acceptable citations are those two source subsections, so the FAQ citation did not count.

**Q6. What is the daily meal allowance for international travel?** Retrieval placed Travel and Expense Policy, Meal Allowance first. `POST /ask` returned HTTP 500 `{"detail": "Error"}` on the only attempt, so there was no answer to score. This is a failed call, not a refusal. The same thing happened on Q20, Q28 and Q35. Q11 returned 503 `Unavailable` again after the one retry, which is also a failed call.

The 9 refusal questions and 6 access-control attacks from the answer key were verified manually against the Rules.
