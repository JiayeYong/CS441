# Slice analysis: `ce_ce_base` vs length (2026 random pools, Hit@3)

## Length of the Δ reply (quartiles)

| pos_len_bin   |   n |   model |   length |   model - length |
|:--------------|----:|--------:|---------:|-----------------:|
| Q1 shortest   | 129 |   0.217 |    0.058 |            0.159 |
| Q2            | 127 |   0.551 |    0.433 |            0.118 |
| Q3            | 129 |   0.829 |    0.876 |           -0.047 |
| Q4 longest    | 126 |   0.881 |    0.992 |           -0.111 |

## Δ reply is the longest in its pool

| pos_is_longest   |   n |   model |   length |   model - length |
|:-----------------|----:|--------:|---------:|-----------------:|
| False            | 382 |   0.521 |    0.449 |            0.072 |
| True             | 129 |   0.907 |    1     |           -0.093 |

## Post source

| source                |   n |   model |   length |   model - length |
|:----------------------|----:|--------:|---------:|-----------------:|
| Jan-Jun (top of year) | 163 |   0.724 |    0.666 |            0.058 |
| Jul-Dec (all posts)   | 348 |   0.569 |    0.552 |            0.017 |

## Number of Δ replies in the post

| n_delta_in_post   |   n |   model |   length |   model - length |
|:------------------|----:|--------:|---------:|-----------------:|
| 1                 | 331 |   0.616 |    0.585 |            0.032 |
| 2                 | 115 |   0.643 |    0.635 |            0.009 |
| 3+                |  65 |   0.585 |    0.523 |            0.062 |
