# Niche fine-tuning tasks for a first-time fine-tuner (KIM portfolio)

Research date: 2026-12-22. Builds on [fine-tune-vs-frontier.md](fine-tune-vs-frontier.md) (Banking77, CLINC150, Bitext, ABCD, tau-bench are not repeated). "Verified" means I read the dataset page or paper text. Anything else is marked **unverified**.

## New terms (one line each)

| Term | Meaning |
|---|---|
| Romanised Hindi / Hinglish | Hindi (often mixed with English) typed in Latin letters, e.g. "mera order kab aayega". The way most Indian customers actually type. |
| Code-mixed / code-switched | One sentence that mixes two languages. |
| Semantic parsing | Turn a sentence into a structured form: an intent plus filled slots (the pieces of information, such as date or item). |
| Exact match (EM) | Share of outputs that equal the reference answer character for character. Very strict. |
| Silver labels | Labels made by rules or models and only spot-checked by humans. Gold = labelled by people. |
| Substitute / Complement | ESCI terms. Substitute = a different product that would also satisfy the query. Complement = a product you would buy together with the right one. |
| Hierarchical F1 (hF) | F1 score that gives partial credit when a predicted category is a near neighbour in the category tree. |

## 1. Summary of verified candidates

| # | Task | Dataset | Size | Human or synthetic | Licence | Metric | Short input |
|---|---|---|---|---|---|---|---|
| A | Romanised Hinglish query to intent+slot parse | [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) | 10,896 human rows: 2,993 train / 1,390 val / 6,513 test ([HF mirror](https://huggingface.co/datasets/WillHeld/hinglish_top)); plus ~170K machine-generated rows | Human (code-switched by native speakers, checked by a second annotator) per [paper](https://arxiv.org/abs/2211.07514) | Apache-2.0 per repo page | Exact match | Yes |
| B | Query-product relevance (E/S/C/I) | [ESCI Shopping Queries](https://github.com/amazon-science/esci-data) | Large version: 99,684 train / 30,969 test queries, 2.6M judgements | Human labels ([paper](https://arxiv.org/abs/2206.06588)) | Apache-2.0 | Macro-F1, micro-F1 | Yes |
| C | Product attribute extraction to JSON | [MAVE](https://github.com/google-research-datasets/MAVE) | 2.2M products, 2.99M attribute-value pairs, 1,257 categories | Silver: rules plus model ensemble, 97.8% precision in a 1,000-sample manual check ([paper](https://arxiv.org/abs/2112.08663)) | CC BY-NC 4.0 (non-commercial) | F1 on exact values; JSON validity | Yes (title plus description snippet) |
| D | Hinglish tweet sentiment | [SemEval-2020 Task 9 SentiMix](https://zenodo.org/records/3974927) | ~20K Hinglish tweets (14K/3K/3K per [participant papers](https://arxiv.org/abs/2008.04277)) | Human, but inter-annotator agreement only 55% ([overview](https://arxiv.org/abs/2008.04277)) | CC BY 4.0 (Zenodo) | Weighted F1 | Yes |
| E | Intent + slots in 5 Indic languages | [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) (hi-IN, kn-IN, ml-IN, ta-IN, te-IN) | 11,514 train / 2,033 dev / 2,974 test per locale; 60 intents, 55 slots | Human translation of SLURP | CC BY 4.0 | Intent accuracy, exact match | Yes |
| F | Hierarchical product categorisation | [Icecat + WDC-222](https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/categorization/) | Icecat 489,902 train / 153,095 test, 370 leaf labels; WDC-222 gold test 2,984 offers, 222 leaves | WDC gold manually reviewed | **Not stated on page** | wF / hF | Yes |

## 2. Published baselines and frontier numbers

| Dataset | Published small/supervised baseline | Published frontier-LLM number |
|---|---|---|
| Hinglish-TOP | mT5-XXL (13B) reaches about 60% EM with 100 human seeds plus CST5 augmentation, equal to 2,000 human examples without it; other points are only in a chart ([CST5 paper](https://arxiv.org/abs/2211.07514)). The 77.8% EM in that paper is for the Spanish-English CSTOP set, not Hinglish. | None found. **Unverified** that anyone has published GPT/Claude/Gemini on it. |
| ESCI | Official Task 2 baseline: macro-F1 0.23, micro-F1 0.62 ([repo](https://github.com/amazon-science/esci-data)) | In [eCeLLM, Table 3](https://arxiv.org/abs/2402.08831) (1-shot, on their ESCI subset): 4-class accuracy GPT-4 Turbo 0.611, Claude 2.1 0.655, Mistral-7B-Instruct 0.529, best task-specific model 0.703, eCeLLM-S (fine-tuned Phi-2, 2.7B) 0.650. Substitute-identification F1: GPT-4 Turbo 0.195 vs eCeLLM-S 0.392 vs eCeLLM-L (fine-tuned 13B) 0.501. 2023-era models; re-run on current ones. |
| MAVE | T5-large end-to-end F1 95.19 on a random 8:1:1 split ([Sabeh et al.](https://arxiv.org/abs/2407.01137)); MAVEQA about 98.3 F1 on selected attributes ([MAVE paper](https://arxiv.org/abs/2112.08663)) | eCeLLM Table 3, AVE F1*: GPT-4 Turbo 0.495, Claude 2.1 0.381, Mistral-7B-Instruct 0.369 vs fine-tuned Mistral-7B 0.662 |
| SentiMix Hinglish | Best shared-task system 75.0% F1 ([overview](https://arxiv.org/abs/2008.04277)) | None found |
| MASSIVE hi-IN | XLM-R full-data: 85.8 intent accuracy, 75.7 EM; mT5 text-to-text 85.6 / 73.6 (figures from a secondary search summary of the paper's appendix tables, mapping to tables **unverified**; [paper](https://arxiv.org/abs/2204.08582)) | None found |
| WDC-222 | Best: wF 0.78, hF 0.85 (neural net + LCPN FastText); Icecat itself about 0.99 ([page](https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/categorization/)) | None found |

## 3. Notes per candidate

### A. Hinglish-TOP (best "niche" match)
- Verified from the [paper](https://arxiv.org/abs/2211.07514): written in **Roman script**, 3.56 language switches per utterance, avg 4.36 Hindi and 3.82 English tokens, vocabulary 1,931 Romanised Hindi words. Example: "do ghante ke liye alarm set kardo" (HF card).
- 8 domains: alarm, event, messaging, music, navigation, reminder, timer, weather. These are voice-assistant commands, not support tickets, so the transfer to KIM is the skill (Hinglish to structured output), not the vocabulary.
- Output is a bracketed parse with intent and slot labels from the TOP schema, so a frontier model must learn the format from few-shot examples. That is where a fine-tune wins, and EM is unforgiving.
- Test set (6,513) is bigger than train (2,993), so the held-out score is trustworthy.
- Caveat: the "170K" rows are machine-generated by mT5; use only the human folder for evaluation.

### B. ESCI
- Labels: Exact, Substitute, Complement, Irrelevant. Languages: English, Spanish, Japanese ([repo](https://github.com/amazon-science/esci-data)).
- The unusual part is Amazon's label convention, especially Substitute vs Complement; a prompted model has to guess it. The eCeLLM numbers above show a 2.7B model beating GPT-4 Turbo on it.
- Easier path: [ECInstruct](https://huggingface.co/datasets/NingLab/ECInstruct) already packages ESCI (4-class, substitute, ranking) and MAVE-style extraction as instruction data (116,528 rows in splits, tagged CC BY 4.0, but the card says to check each source licence; ESCI part is Apache-2.0, Amazon Review part licence is **not listed**).

### C. MAVE
- Fits the "strict JSON" requirement well: emit `{"attribute": "value"}` and check parse rate plus value F1.
- Obtaining it is the hard part: the repo holds only labels; the text must be rebuilt from Amazon Review Data 2018 with an Apache Beam job that "takes a few hours" ([repo](https://github.com/google-research-datasets/MAVE)). The repo is archived. ECInstruct avoids this.
- Labels are silver, and [ImplicitAVE](https://arxiv.org/abs/2404.15592) argues they contain inaccuracies (I did not check this claim).
- CC BY-NC 4.0 is fine for a portfolio, not for a commercial product.

### D to F (weaker fits)
- **D SentiMix:** Roman-script Hinglish confirmed ([overview](https://arxiv.org/abs/2008.04277)), but tweets are not support text, and 55% annotator agreement caps the score. Whether test labels are in the Zenodo zip is **unverified**.
- **E MASSIVE:** real human data, but I could not confirm the script of hi-IN rows (likely Devanagari, not Romanised). Converting to Roman script yourself would make it synthetic Romanisation. Its domains (alarm, play, takeaway) are not ecommerce.
- **F Categorisation:** Icecat is electronics-heavy, near-saturated (0.99), so little to learn; WDC-222 has no train split and no stated licence. Rakuten (3,008 labels, 1M titles) is the true "deep taxonomy" set but its terms are registration-based and research-only per [challenge pages](https://sigir-ecom.github.io/ecom2018/data-task.html) (exact 2018 licence **unverified**).

## 4. Rejected or avoid

| Item | Why |
|---|---|
| [ai4privacy openpii-1m](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m) and siblings | Tagged synthetic. CC BY 4.0 for openpii; other siblings are "other" or "All Rights Reserved". Hindi coverage not confirmed on the card. Fails the "not templated" rule. |
| Kaggle [Hinglish customer service conversations](https://www.kaggle.com/datasets/omenkj/customer-service-conversations-in-english-hindi) (1M rows) | Only seen via a search summary, which says it looks template-generated. Primary check not done. Treat as Bitext-like. |
| [HinglishIQ](https://github.com/psychic-coder/HinglishIQ) | Summary says synthetic. Not verified directly. |
| [Yugrathee28/Hinglish-dataset](https://huggingface.co/datasets/Yugrathee28/Hinglish-dataset) | Public part is a 5k teaser; full set needs written consent. |
| Kaggle [E-Commerce Support & Returns](https://www.kaggle.com/datasets/yashch05/e-commerce-customer-support-and-returns-dataset) | CC0 but tagged synthetic. |
| Return-reason classification | Search found only proprietary data ([ECNLP 2024](https://aclanthology.org/2024.ecnlp-1.1.pdf), Amazon paper). No public human-labelled set found. |
| SemEval-2014 ABSA (laptops/restaurants) | I found no explicit data licence; Kaggle mirror says "© Original Authors". English only. |
| [CFPB complaints](https://www.kaggle.com/datasets/selener/consumer-complaint-database) | Real, US Government Works licence, but US finance, long narratives, not Indian. Primary page not checked. |
| Hinglish ABSA repos ([SentiMix ABSA](https://github.com/arpit467/SentiMix)) | 420 reviews in the ecommerce set, no licence seen. Too small. |
| [Bhasha-Abhijnaanam](https://huggingface.co/datasets/ai4bharat/Bhasha-Abhijnaanam) | CC0, Romanised, 22 languages, but only language ID, and is a test set. Useful for a side check, not a project. |

Gap worth stating: no public, human-written, Romanised Hinglish ecommerce **support** dataset turned up. Hinglish-TOP is the closest real, Romanised, human-labelled set.

## 5. Ranked top 3

| Rank | Task | Dataset | Metric | Base model (my suggestion, not tested) |
|---|---|---|---|---|
| 1 | Hinglish query to structured parse | Hinglish-TOP, human folder | Exact match on the 6,513 test rows, plus parse validity | Qwen2.5-3B or Gemma-3-4B, LoRA via MLX-LM |
| 2 | Query-product relevance, 4-class plus substitute detection | ESCI (via ECInstruct or the raw repo), English | Accuracy, macro-F1, substitute F1 | Qwen2.5-3B or Phi-class 2.7B (eCeLLM-S precedent) |
| 3 | Attribute extraction to JSON | MAVE (via ECInstruct AVE subset) | F1 on values, JSON validity rate | Qwen2.5-3B |

**1. Hinglish-TOP.**
- Why niche: Romanised Hindi plus an unusual output grammar, with a real human test set. KIM's customers type this way.
- Why KIM cares: their agent must understand Hinglish messages and turn them into actions.
- Frontier comparison: give GPT/Claude/Gemini the same 500-row test sample with 0, 5 and 20 examples; report EM and the share of outputs that parse. Expect format errors to cost the frontier models, which is a fair, honest finding.
- Main risk: domains are assistant commands (alarms, music), not support, so say so in the write-up. Only 2,993 training rows; the paper's 60% EM figure is for a 13B model, so a 3B result may be lower.

**2. ESCI relevance.**
- Why niche: Amazon's E/S/C/I label convention, especially Substitute vs Complement, is learnt from data rather than inferred.
- Why KIM cares: matching a customer's request to the right product, and offering the right alternative when an item is out of stock.
- Frontier comparison: same 1,000 test pairs, few-shot prompts, report accuracy, macro-F1 and substitute F1. The eCeLLM table gives a ready-made reference (GPT-4 Turbo 0.611 accuracy, substitute F1 0.195).
- Main risk: label noise limits the ceiling (best published accuracy is about 0.70), and it is English-only, so the "Indian" angle is weak. Best data path (ECInstruct) has a mixed licence card.

**3. MAVE attribute extraction.**
- Why niche: strict JSON over 705 attributes and 1,257 categories, silver labels with a specific "evidence span" convention.
- Why KIM cares: catalogue clean-up and answering "does this have X" from listings.
- Frontier comparison: same prompt and schema for each model, report value F1 and JSON validity. Reference: GPT-4 Turbo 0.495 vs fine-tuned Mistral-7B 0.662 (eCeLLM).
- Main risk: rebuilding the data from Amazon 2018 metadata is slow and the repo is archived; silver labels and CC BY-NC licence. English only.

## 6. Could not verify

- Whether any paper reports frontier-LLM results on Hinglish-TOP, SentiMix, MASSIVE hi-IN or WDC-222.
- Script of MASSIVE hi-IN rows; exact per-table mapping of the hi-IN baseline numbers.
- Whether SentiMix test labels are public in the Zenodo archive.
- Licence of WDC-222/Icecat download and of the Rakuten 2018 data.
- eCeLLM's ESCI test subset is not identical to the official ESCI test split, so its numbers are not directly comparable with the official 0.62 micro-F1.
- The Kaggle/GitHub Hinglish support datasets (synthetic claims), and the ImplicitAVE criticism of MAVE labels, were read only through search summaries.
