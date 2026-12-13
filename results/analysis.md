# Slice analysis: `ce_ce_base` vs length (2026 random pools, Hit@3)

## Length of the Δ reply (quartiles)

| pos_len_bin   |   n |   model |   length |   model - length |
|:--------------|----:|--------:|---------:|-----------------:|
| Q1 shortest   | 129 |   0.171 |    0.058 |            0.112 |
| Q2            | 127 |   0.48  |    0.433 |            0.047 |
| Q3            | 129 |   0.806 |    0.876 |           -0.07  |
| Q4 longest    | 126 |   0.992 |    0.992 |            0     |

## Δ reply is the longest in its pool

| pos_is_longest   |   n |   model |   length |   model - length |
|:-----------------|----:|--------:|---------:|-----------------:|
| False            | 382 |   0.482 |    0.449 |            0.033 |
| True             | 129 |   0.992 |    1     |           -0.008 |

## Post source

| source                |   n |   model |   length |   model - length |
|:----------------------|----:|--------:|---------:|-----------------:|
| Jan-Jun (top of year) | 163 |   0.718 |    0.666 |            0.052 |
| Jul-Dec (all posts)   | 348 |   0.56  |    0.552 |            0.009 |

## Number of Δ replies in the post

| n_delta_in_post   |   n |   model |   length |   model - length |
|:------------------|----:|--------:|---------:|-----------------:|
| 1                 | 331 |   0.598 |    0.585 |            0.014 |
| 2                 | 115 |   0.687 |    0.635 |            0.052 |
| 3+                |  65 |   0.538 |    0.523 |            0.015 |
