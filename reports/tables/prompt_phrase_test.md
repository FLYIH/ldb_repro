# Edit prompt test (pilot split, 60 items, alpha = 0.5)

Evaluation always uses the full target caption. dmask = mean |edit - source| inside the mask (0-1).

| setting                     |   N |   success_strict |   success_vlm |   p_art |   dmask |   CS_D |   CS_L |   LPIPS_bg |
|:----------------------------|----:|-----------------:|--------------:|--------:|--------:|-------:|-------:|-----------:|
| LDB n=8, full caption       |  60 |            0.067 |         0.417 |   0.15  |   0.079 |  8.043 | 22.849 |      1.702 |
| LDB n=8, edited words only  |  60 |            0.067 |         0.417 |   0.169 |   0.078 |  9.496 | 21.779 |      1.626 |
| LDB n=18, full caption      |  60 |            0.55  |         0.683 |   0.035 |   0.138 | 15.727 | 25.237 |      1.935 |
| LDB n=18, edited words only |  60 |            0.483 |         0.6   |   0.099 |   0.138 | 17.08  | 21.675 |      1.94  |
| BLD (full caption)          |  60 |            0.733 |         0.75  |   0.019 |   0.289 | 18.133 | 26.174 |      1.686 |
| BrushNet (full caption)     |  60 |            0.733 |         0.75  |   0.012 |   0.294 | 16.313 | 25.787 |      2.862 |
