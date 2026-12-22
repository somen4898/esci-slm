# ESCI relevance

Judging how well a product in Amazon search results matches the shopper's search. Label definitions are from the [ESCI paper](https://arxiv.org/abs/2206.06588), section 1.

## Language

**Query**:
The text a shopper typed into product search, e.g. "running shoes".
_Avoid_: search, question

**Judgement**:
One query–product pair with its human-assigned ESCI label. Each query has about 19 judgements.
_Avoid_: example, row, sample

**ESCI label**:
One of four relevance classes for a judgement: Exact, Substitute, Complement, Irrelevant.
_Avoid_: class, category, relevance score

**Exact (E)**:
The product is relevant and meets every specification in the query (a 24oz plastic bottle for "plastic water bottle 24oz").

**Substitute (S)**:
The product misses some part of the query but could do the same job (a fleece for "sweater").

**Complement (C)**:
The product doesn't meet the query but is used together with an exact match (track pants for "running shoes").

**Irrelevant (I)**:
The product is unrelated, or misses a central part of the query (wheat bread for "gluten-free bread").
