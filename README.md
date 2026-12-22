# esci-slm

**Can a small fine-tuned open model judge ecommerce search relevance as well as a frontier API, for a fraction of the cost and latency?**

Task: given a shopping query and a product, label the pair **Exact**, **Substitute**, **Complement** or **Irrelevant** ([Amazon ESCI](https://github.com/amazon-science/esci-data), Apache-2.0).

We compare a LoRA fine-tuned small model with prompted frontier models and an encoder baseline, on the same held-out test set, reporting accuracy, macro-F1, cost per 1,000 requests and p50/p95 latency.

Status: research done ([docs/research](docs/research)), pipeline not started.
