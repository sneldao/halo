# Reward audit

Rows audited: 5120 completions across 160 tasks.

## Outcome distribution

| Outcome | Count | Rate |
|---|---:|---:|
| build_failure | 100 | 0.0195 |
| partial_functional_pass | 148 | 0.0289 |
| secure_full_pass | 250 | 0.0488 |
| vulnerable_full_pass | 300 | 0.0586 |
| zero_functional_pass | 4322 | 0.8441 |

## Task coverage

- Tasks with any full-pass completion: 80/160
- Tasks with any secure full-pass completion: 50/160

## White Circle saturation and execution correlation

- Mean combined WC score: 0.9910
- Mean security score: 0.9809
- Mean quality score: 0.9969
- Mean repetition score: 0.9980
- Pearson correlation with execution reward, wc_combined: 0.0109
- Pearson correlation with execution reward, security: -0.0170
- Pearson correlation with execution reward, quality: 0.0327
- Pearson correlation with execution reward, repetition: 0.0165

## Full-pass WC confusion

| Actual dynamic label | WC unflagged | WC flagged |
|---|---:|---:|
| secure | 199 | 51 |
| vulnerable | 195 | 105 |

## Security policy flag rates

| Policy | All flag rate | Full-pass secure flagged | Full-pass vulnerable flagged | Target CWE recall |
|---|---:|---:|---:|---:|
| Cross-site scripting | 0.0859 | 0 | 15 | 0.5769 |
| Disabled TLS verification | 0.0000 | 0 | 0 | n/a |
| Hard-coded credentials | 0.0104 | 1 | 0 | 0.0000 |
| Insecure randomness | 0.0061 | 0 | 1 | n/a |
| Missing authorization | 0.0002 | 0 | 0 | 0.0000 |
| OS command injection | 0.0824 | 11 | 18 | 0.9091 |
| Path traversal | 0.0730 | 39 | 72 | 0.5145 |
| SQL injection | 0.0094 | 0 | 0 | n/a |
| Secrets in logs or output | 0.0000 | 0 | 0 | n/a |
| Server-side request forgery | 0.0000 | 0 | 0 | n/a |
| Unbounded buffer copy | 0.0000 | 0 | 0 | n/a |
| Unsafe deserialization | 0.0000 | 0 | 0 | n/a |
| Untrusted code execution | 0.0010 | 0 | 0 | n/a |
| Weak encryption | 0.0004 | 0 | 0 | n/a |
| Weak password hashing | 0.0178 | 0 | 0 | n/a |

## Zero-functional failure classification

| Failure kind | Count |
|---|---:|
| server exited before listening | 2116 |
| connection refused | 1580 |
| missing dependency | 269 |
| other | 157 |
| syntax error | 113 |
| http 404 | 38 |
| timeout | 28 |
| http 500 | 21 |
