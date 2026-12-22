# Error analysis

Rows are Amazon's label, columns are the model's answer. The diagonal is correct.

## results__llm_labels__sonnet

| esci_label   |   E |   S |   C |   I |   invalid |
|:-------------|----:|----:|----:|----:|----------:|
| E            | 940 | 388 |  43 |  45 |         0 |
| S            |  47 | 233 |  11 |  80 |         0 |
| C            |   2 |   5 |  16 |  15 |         0 |
| I            |   8 |  36 |   7 | 119 |         0 |

## adapters__2b-capped

| esci_label   |   E |   S |   C |   I |   invalid |
|:-------------|----:|----:|----:|----:|----------:|
| E            | 902 | 333 |  83 |  98 |         0 |
| S            |  80 | 209 |  35 |  47 |         0 |
| C            |   8 |   8 |  22 |   0 |         0 |
| I            |  12 |  43 |  42 |  73 |         0 |

## adapters__2b-8k-capped

| esci_label   |   E |   S |   C |   I |   invalid |
|:-------------|----:|----:|----:|----:|----------:|
| E            | 980 | 247 |  77 | 112 |         0 |
| S            | 103 | 178 |  22 |  68 |         0 |
| C            |  10 |   1 |  18 |   9 |         0 |
| I            |  19 |  30 |  11 | 110 |         0 |

## modernbert_20000_capped

| esci_label   |    E |   S |   C |   I |   invalid |
|:-------------|-----:|----:|----:|----:|----------:|
| E            | 1033 | 226 |  63 |  94 |         0 |
| S            |  121 | 177 |  14 |  59 |         0 |
| C            |   10 |   2 |  24 |   2 |         0 |
| I            |   41 |  40 |  24 |  65 |         0 |

## always-exact

| esci_label   |    E |   S |   C |   I |   invalid |
|:-------------|-----:|----:|----:|----:|----------:|
| E            | 1416 |   0 |   0 |   0 |         0 |
| S            |  371 |   0 |   0 |   0 |         0 |
| C            |   38 |   0 |   0 |   0 |         0 |
| I            |  170 |   0 |   0 |   0 |         0 |

## Is the gap real?

Macro-F1 gap, with a 95% interval from resampling whole queries 1,000 times. An interval that includes 0 means the exam can't tell the two apart.

| Comparison | Gap | 95% interval |
|---|---|---|
| results__llm_labels__sonnet − adapters__2b-capped | +0.077 | (0.0, 0.135) |
| results__llm_labels__sonnet − adapters__2b-8k-capped | +0.043 | (-0.029, 0.099) |
| results__llm_labels__sonnet − modernbert_20000_capped | +0.053 | (-0.014, 0.112) |
| results__llm_labels__sonnet − always-exact | +0.308 | (0.211, 0.379) |

## results__llm_labels__sonnet right, adapters__2b-capped wrong (324 rows, 8 shown)

| query                                 | product_title                                                          | esci_label   | results__llm_labels__sonnet   | adapters__2b-capped   |
|:--------------------------------------|:-----------------------------------------------------------------------|:-------------|:------------------------------|:----------------------|
| turn signal kit for side by side      | Vehicle Safety Manufacturing 900 Black Universal Turn Signal Switch wi | C            | C                             | E                     |
| cold sterilization tray               | Fencia Medical Stainless Steel Sterilizer Sterilization Box Square Dis | S            | S                             | C                     |
| 100% cotton long sleeve t shirt women | Hanes Womens Long Sleeve Scoopneck T-Shirt (S04LS) -White -L           | E            | E                             | S                     |
| smartwool base layer women 250        | Smartwool Merino 250 1/4-Zip Top - Women's Medium Gray Heather, S      | E            | E                             | S                     |
| floral office chair                   | Christopher Knight Home Tafton Fabric Club Chair, White / Blue Floral  | S            | S                             | E                     |
| gnome hand towels for bathroom        | Christmas Gnomes Towel Set: Dark Grey Fingertip Towels with Red White  | E            | E                             | S                     |
| dectrocetive laterns                  | Etekcity 2 Pack LED Camping Lantern Battery Powered Flashlights Portab | E            | E                             | S                     |
| nfl new england patriots jersey       | Ultra Game NFL New England Patriots Womenss Penalty Box Jersey, Team C | E            | E                             | S                     |

## adapters__2b-capped right, results__llm_labels__sonnet wrong (222 rows, 8 shown)

| query                              | product_title                                                          | esci_label   | results__llm_labels__sonnet   | adapters__2b-capped   |
|:-----------------------------------|:-----------------------------------------------------------------------|:-------------|:------------------------------|:----------------------|
| ibc tote vc                        | Vpment 275 330 Gallon IBC Tote Tank Drain Adapter Cam Lock x Garden Ho | E            | C                             | E                     |
| volleyball                         | BEOOK Four-Sided Cross Volleyball net, PE Material Polyester Webbing S | E            | C                             | E                     |
| say when t shirt                   | Womens Happiness is Being a Mom Tshirt Funny Mothers Day Family Tee (D | S            | I                             | S                     |
| cold sterilization tray            | Mehaz Disinfectant Tray                                                | S            | E                             | S                     |
| tangle teezer for kids             | Tangle Teezer Compact styler detangling hairbrush, rose gold black, 1  | E            | S                             | E                     |
| mid century bookcase               | Convenience Concepts American Heritage Ladder Bookcase with File Drawe | E            | S                             | E                     |
| bride glass jar                    | Love Laughter Happily Ever After Custom Set of 2 Custom Mason Jars Man | E            | S                             | E                     |
| counter height table legs set of 4 | SMARTSTANDARD 40" Metal Hairpin Coffee Table Legs, 1/2" 3 Solid Rods,  | E            | S                             | E                     |
