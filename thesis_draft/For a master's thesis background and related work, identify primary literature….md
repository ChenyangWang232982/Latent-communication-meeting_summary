# For a master's thesis background and related work, identify primary literature…

**Question:** For a master's thesis background and related work, identify primary literature and exact DOI or arXiv identifiers in this narrative order: (1) LLM latent communication and uncertainty about real application quality and cost, especially Beyond Tokens by Yingzhuo Liu arXiv 2606.05711 sections 7.5 and 7.7; (2) why long multi-speaker meeting summarization benefits from evidence reuse, QMSum and long dialogue evidence dispersion; (3) why choose receiver-conditioned CacheBack Rossi arXiv 2609.32046, evidence from FanOutQA with comparison scope, and distinction from LatentMAS if indexed; (4) semantic retrieval and cross-window evidence co-location, separating evidence selection from final factuality; (5) related work such as SummN and recent relevant verified work if available. Separate source claims from this thesis's proposed workflow, which computes source KV once, selects source positions, retrieves supplementary evidence only from globally selected distant blocks for local chronological windows, and synthesizes ordered text reports with global selected KV. Provide concise evidence map, flag preprints and uncertain claims. English sources; no library changes.

# Thesis Background on **Latent Communication** and **Meeting Summarization**

Long-context meeting summarization appears to benefit from evidence selection and reuse, and receiver-conditioned latent communication is a plausible systems mechanism for doing that efficiently, but the literature does not yet validate the full workflow you propose end to end. The strongest support is modular: latent communication can reduce decode/encode overhead under compatible conditions, QMSum-style meeting summarization is hard because relevant evidence is sparse and dispersed, and query-conditioned selection improves transfer on evidence-intensive QA benchmarks; the weakest part is the exact combination of globally selected KV, distant-block retrieval, local chronological windows, and final ordered report synthesis, which remains a thesis proposal rather than an established result [[1.1]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[2.1]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[3.1]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[4.1]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/).

## 1. Introduction

This literature centers on five linked questions: whether latent communication helps in practice, why long meetings need evidence reuse, why receiver-conditioned CacheBack is a defensible communication choice, how semantic retrieval and cross-window co-location relate to factuality, and where your thesis departs from prior work [[1.2]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[2.2]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[5.1]](https://consensus.app/papers/kirstein-kumar-reframe-the-meeting-summarization-scope-factbased/w:4cc09888-31a0-48d3-be29-6f96787ab018/). The core caution from the latent-communication side is that reported speedups and accuracy gains are highly conditional on matched backbones, hardware, context lengths, and latency definitions, so benchmark wins do not automatically transfer to real meeting systems [[1.3]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[1.4]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[1.5]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/).

| Retrieved | Eligible | Included |
|-----------|----------|----------|
| 2.8M | 372 | 100 | 

**Figure 1:** Search and screening flow for included literature

The literature splits cleanly between source claims and thesis claims. Source claims support query-conditioned evidence selection, modular retrieval-then-summarize pipelines, and non-prefix KV reuse under selective recomputation [[3.2]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[2.3]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[6.1]](https://consensus.app/papers/yao-li-cacheblend-fast-large-language-model-serving-for/w:704eebeb-353f-4923-8f3f-953f1514f227/). No retrieved paper establishes your exact workflow of computing source KV once, globally selecting source positions, retrieving supplementary evidence only from globally selected distant blocks for local chronological windows, and then synthesizing ordered text reports with global selected KV, so that workflow should be framed as the thesis contribution, not as prior validated practice [[1.6]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[1.7]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[7.1]](https://consensus.app/papers/yang-retrievedspan-training-for-efficient-queryfocused/w:cdc7056c-edec-4617-8f05-65fa40b25bc7/).

## 2. Methods

This search ran over 220 million research papers in Consensus, drawing on Semantic Scholar, PubMed, and other sources. It focused on primary English-language papers named by the user and their nearest research neighborhoods in latent communication, long meeting summarization, long-context retrieval, KV-cache reuse, and factuality evaluation.

| Retrieved | Eligible | Included |
|-----------|----------|----------|
| 2.8M | 372 | 100 | 

**Figure 2:** Literature review search funnel and inclusion flow

Searches combined exact paper resolution with forward/backward neighborhood expansion across latent communication, QMSum-style meeting summarization, long-context evidence use, and non-prefix KV reuse.

## 3. Results

### 3.1 Key Papers

The anchor papers are QMSum for the task definition, SummN and long-dialogue retrieval work for long-input summarization structure, Beyond Tokens for the latent-communication design space and its deployment caveats, and CacheBack for receiver-conditioned latent communication under evidence-intensive workloads [[3.1]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[8.1]](https://consensus.app/papers/zhang-ni-summn-a-multistage-summarization-framework-for/w:80b4308b-fcf8-4ac3-8fb9-de29207c4960/) [[1.8]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[4.2]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/). FanOutQA matters here less as a meeting benchmark than as a controlled split-evidence setting that makes communication bottlenecks and evidence-retention tradeoffs measurable [[9.1]](https://consensus.app/papers/zhu-hwang-fanoutqa-a-multihop-multidocument-question/w:4e277882-3f76-4afe-8a16-f6de66d39786/) [[9.2]](https://consensus.app/papers/zhu-hwang-fanoutqa-a-multihop-multidocument-question/w:4e277882-3f76-4afe-8a16-f6de66d39786/).

| Paper | Summary |
|---|---|
| [[3]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) | Defines query-based meeting summarization and locate-then-summarize [[3.2]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) |
| [[4]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) | Receiver-conditioned latent position selection for FanOutQA [[4.3]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) |
| [[1]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) | Survey of latent communication limits and deployment conditions [[1.9]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) |

**Figure 3:** Key papers anchoring the review corpus

### 3.2 Latent Communication

Beyond Tokens is a survey preprint, not a primary experimental paper, so it is best used to frame uncertainty rather than to prove effectiveness [[1.10]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[1.11]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/). Its most thesis-relevant claims in sections 7.5 and 7.7 are that cross-paper comparison is confounded by different backbones, hardware, prompts, and latency boundaries, and that deployment depends on a break-even condition where saved decode or prefill must exceed transfer, alignment, and injection costs [[1.3]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[1.6]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[1.4]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/). The survey also separates semantic latent messaging from systems-level cache reuse and from internalized debate, which is important for your framing because a thesis about evidence transfer should not blur “better communication” with mere prefill avoidance [[1.12]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[1.13]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/).

Primary latent-communication experiments are mixed in scope. LatentMAS reports up to 14.6% accuracy gains and 4.0-4.3× faster end-to-end inference than text baselines, but it uses full-cache relay and assumes favorable compatibility conditions [[10.1]](https://consensus.app/papers/zou-qiu-latent-collaboration-in-multiagent-systems/w:ab8588df-ce5f-4a9b-a1d6-663772fecca3/) [[10.2]](https://consensus.app/papers/zou-qiu-latent-collaboration-in-multiagent-systems/w:ab8588df-ce5f-4a9b-a1d6-663772fecca3/). Cache-to-Cache reports 3.1-5.4% gains over text communication with about 2.5× speedup, but requires learned projection and fusion of KV state [[11.1]](https://consensus.app/papers/fu-min-cachetocache-direct-semantic-communication-between/w:20ebd9f8-22e2-47a4-ae81-cb9b9a777de0/) [[11.2]](https://consensus.app/papers/fu-min-cachetocache-direct-semantic-communication-between/w:20ebd9f8-22e2-47a4-ae81-cb9b9a777de0/). A causal audit argues that benchmark deltas alone do not establish example-specific latent-thought transmission, and that a large total cache effect can exist without a pairing effect [[12.1]](https://consensus.app/papers/cheng-das-when-does-latent-communication-pay-a-causal-audit/w:238e3302-f0f7-4185-ac58-3b50848193a4/) [[12.2]](https://consensus.app/papers/cheng-das-when-does-latent-communication-pay-a-causal-audit/w:238e3302-f0f7-4185-ac58-3b50848193a4/).

### 3.3 Meeting Evidence Reuse

QMSum was built because a single short summary often fails to capture long, multi-topic, multi-speaker meetings, and because users ask facet-specific questions about opinions, reasons, and decisions [[3.3]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[3.4]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[3.5]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/). It includes 1,808 query-summary pairs over 232 meetings with annotated relevant spans, explicitly supporting a locate-then-summarize formulation [[3.6]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[3.7]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/). Relevant spans may be scattered and non-contiguous, which directly motivates evidence reuse and cross-window aggregation rather than purely local chunk summarization [[3.8]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[3.9]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/).

Long-dialogue work repeatedly finds that relevant information is more context-dependent and sparsely distributed than in news, and that retrieve-then-summarize tends to outperform simple end-to-end truncation for QMSum-like settings [[2.1]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[2.3]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[13.1]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:08c0c33f-1df9-4a86-9d2d-0204ab98b725/). The gap between practical retrievers and gold spans remains large, implying that better evidence selection, not just larger summarizers, is still a bottleneck [[13.2]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:08c0c33f-1df9-4a86-9d2d-0204ab98b725/) [[3.10]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/). SummScreen reinforces the same structural problem outside meetings: plot evidence is scattered across whole transcripts and models still underuse available input, with oracle extraction outperforming benchmarked systems [[14.1]](https://consensus.app/papers/chen-chu-summscreen-a-dataset-for-abstractive-screenplay/w:5e79b817-e7af-407e-a5c0-e04ab4fe9065/) [[14.2]](https://consensus.app/papers/chen-chu-summscreen-a-dataset-for-abstractive-screenplay/w:5e79b817-e7af-407e-a5c0-e04ab4fe9065/).

### 3.4 CacheBack, Retrieval, and Separation of Selection From Factuality

CacheBack’s main distinction from LatentMAS is that it does not transmit the sender’s full sequence by default; it conditions message content on the receiver’s information need and selects sender positions using the receiver query [[4.4]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.3]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.5]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/). On FanOutQA, it improves strict accuracy by 7.3-20.7 points and reduces median time to end of answer by 1.3-8.0× relative to same-size text across model families, while removing 94% of sender positions at one operating point [[4.6]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.1]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.7]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/). The comparison scope is narrower than “latent communication beats text in general”: both channels are matched on the same receiver query, and the change is how the message is constructed, not what information need is being served [[4.8]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.9]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/).

A compact comparison is below.

| Dimension | CacheBack | LatentMAS | Citations |
|---|---|---|---|
| Message content | Query-selected positions | Full prefill+decode KV | [[4.10]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[1.14]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) |
| Query dependence | Receiver-conditioned | Fixed full-state relay | [[4.11]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.12]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) |
| Long-context risk | Limits re-expansion | Receiver context grows linearly | [[4.13]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.14]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) |
| Best evidence here | FanOutQA, LongBench v2 | Reasoning/code benchmarks | [[4.15]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[10.1]](https://consensus.app/papers/zou-qiu-latent-collaboration-in-multiagent-systems/w:ab8588df-ce5f-4a9b-a1d6-663772fecca3/) |

**Figure 4:** Receiver-conditioned CacheBack versus full-cache LatentMAS

For retrieval and co-location, the strongest support is modular rather than meeting-specific. CacheBlend shows that independently cached chunks are often not reusable as-is because missing cross-chunk attention hurts quality, and selective recomputation can recover quality while improving TTFT 2.2-3.3× [[6.2]](https://consensus.app/papers/yao-li-cacheblend-fast-large-language-model-serving-for/w:704eebeb-353f-4923-8f3f-953f1514f227/) [[6.1]](https://consensus.app/papers/yao-li-cacheblend-fast-large-language-model-serving-for/w:704eebeb-353f-4923-8f3f-953f1514f227/) [[6.3]](https://consensus.app/papers/yao-li-cacheblend-fast-large-language-model-serving-for/w:704eebeb-353f-4923-8f3f-953f1514f227/). KVLink similarly finds that separately encoded documents lose cross-document dependencies unless position and linking are restored [[15.1]](https://consensus.app/papers/yang-hou-kvlink-accelerating-large-language-models-via/w:c771f2e4-5361-4175-a13e-38dd499cebc5/) [[15.2]](https://consensus.app/papers/yang-hou-kvlink-accelerating-large-language-models-via/w:c771f2e4-5361-4175-a13e-38dd499cebc5/). LongRAG argues that retrieved evidence is often scattered across locations and that mapping chunks back to source paragraphs recovers global context and order before downstream reasoning [[16.1]](https://consensus.app/papers/zhao-wang-longrag-a-dualperspective-retrievalaugmented/w:4386edbb-eafc-41ca-8677-5af8bc355712/) [[16.2]](https://consensus.app/papers/zhao-wang-longrag-a-dualperspective-retrievalaugmented/w:4386edbb-eafc-41ca-8677-5af8bc355712/).

### Results Timeline

Latent communication and long-dialogue summarization have progressed from long-input handling to evidence-aware reuse.
- **Jan 2020**
  - 1 paper: [[17]](https://consensus.app/papers/zhu-xu-a-hierarchical-network-for-abstractive-meeting/w:5f3e76c6-77d4-47a1-b8b9-1edea16fb764/)
- **Jan 2021**
  - 2 papers: [[2]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[3]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/)
- **Sep 2021**
  - 1 paper: [[13]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:08c0c33f-1df9-4a86-9d2d-0204ab98b725/)
- **Jan 2022**
  - 2 papers: [[8]](https://consensus.app/papers/zhang-ni-summn-a-multistage-summarization-framework-for/w:80b4308b-fcf8-4ac3-8fb9-de29207c4960/) [[14]](https://consensus.app/papers/chen-chu-summscreen-a-dataset-for-abstractive-screenplay/w:5e79b817-e7af-407e-a5c0-e04ab4fe9065/)
- **Jan 2024**
  - 3 papers: [[9]](https://consensus.app/papers/zhu-hwang-fanoutqa-a-multihop-multidocument-question/w:4e277882-3f76-4afe-8a16-f6de66d39786/) [[16]](https://consensus.app/papers/zhao-wang-longrag-a-dualperspective-retrievalaugmented/w:4386edbb-eafc-41ca-8677-5af8bc355712/) [[18]](https://consensus.app/papers/tang-shalyminov-tofueval-evaluating-hallucinations-of-llms-on/w:de6b6988-be97-4195-9313-9b33591414d7/)
- **Jan 2025**
  - 2 papers: [[5]](https://consensus.app/papers/kirstein-kumar-reframe-the-meeting-summarization-scope-factbased/w:4cc09888-31a0-48d3-be29-6f96787ab018/) [[15]](https://consensus.app/papers/yang-hou-kvlink-accelerating-large-language-models-via/w:c771f2e4-5361-4175-a13e-38dd499cebc5/)
- **Mar 2025**
  - 1 paper: [[6]](https://consensus.app/papers/yao-li-cacheblend-fast-large-language-model-serving-for/w:704eebeb-353f-4923-8f3f-953f1514f227/)
- **Apr 2026**
  - 1 paper: [[11]](https://consensus.app/papers/fu-min-cachetocache-direct-semantic-communication-between/w:20ebd9f8-22e2-47a4-ae81-cb9b9a777de0/)
- **Jun 2026**
  - 1 paper: [[1]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/)
- **Aug 2026**
  - 2 papers: [[7]](https://consensus.app/papers/yang-retrievedspan-training-for-efficient-queryfocused/w:cdc7056c-edec-4617-8f05-65fa40b25bc7/) [[12]](https://consensus.app/papers/cheng-das-when-does-latent-communication-pay-a-causal-audit/w:238e3302-f0f7-4185-ac58-3b50848193a4/)
- **Sep 2026**
  - 4 papers: [[4]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[10]](https://consensus.app/papers/zou-qiu-latent-collaboration-in-multiagent-systems/w:ab8588df-ce5f-4a9b-a1d6-663772fecca3/) [[19]](https://consensus.app/papers/wang-chen-prophetkv-userquerydriven-selective-recomputation/w:fddcff0a-0a41-4115-aa4a-9965e9e8b47a/) [[20]](https://consensus.app/papers/xia-pamnani-lazyattention-efficient-retrievalaugmented/w:6e5a38f1-d26a-4b49-bc91-8e1c85cc174c/)
**Figure 5:** Timeline of key papers, larger markers indicate more citations

The arc runs from meeting/task formulation and long-input summarization in 2020-2022, through retrieval-oriented query-focused models in 2022-2024, to latent communication and non-prefix KV reuse in 2025-2026. The newest work is strongest on systems mechanisms and weakest on end-to-end validation for meeting summarization specifically [[17.1]](https://consensus.app/papers/zhu-xu-a-hierarchical-network-for-abstractive-meeting/w:5f3e76c6-77d4-47a1-b8b9-1edea16fb764/) [[8.2]](https://consensus.app/papers/zhang-ni-summn-a-multistage-summarization-framework-for/w:80b4308b-fcf8-4ac3-8fb9-de29207c4960/) [[1.2]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/).

### Top Contributors

Based on these 100 papers, **Ming Zhong**, **Yusen Zhang**, and **Yingzhuo Liu** are especially visible in the QMSum, long-dialogue, and latent-communication strands, with ACL/Findings/NAACL as recurrent venues [[3.11]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[8.1]](https://consensus.app/papers/zhang-ni-summn-a-multistage-summarization-framework-for/w:80b4308b-fcf8-4ac3-8fb9-de29207c4960/) [[1.8]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/).

| Type | Name | Papers |
|------|------|--------|
| Author | Ming Zhong | [[3]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[21]](https://consensus.app/papers/zhong-liu-dialoglm-pretrained-model-for-long-dialogue/w:f860391c-4f55-43de-b23b-7351df163152/) [[15]](https://consensus.app/papers/yang-hou-kvlink-accelerating-large-language-models-via/w:c771f2e4-5361-4175-a13e-38dd499cebc5/) |
| Author | Yusen Zhang | [[2]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[8]](https://consensus.app/papers/zhang-ni-summn-a-multistage-summarization-framework-for/w:80b4308b-fcf8-4ac3-8fb9-de29207c4960/) [[22]](https://consensus.app/papers/mao-wu-dyle-dynamic-latent-extraction-for-abstractive/w:2e1c4520-cac8-43ea-8aea-29653af2ace3/) |
| Author | Yingzhuo Liu | [[1]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[3]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[8]](https://consensus.app/papers/zhang-ni-summn-a-multistage-summarization-framework-for/w:80b4308b-fcf8-4ac3-8fb9-de29207c4960/) |
| Journal | *arXiv* | [[1]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[4]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) |
| Journal | *ACL* | [[8]](https://consensus.app/papers/zhang-ni-summn-a-multistage-summarization-framework-for/w:80b4308b-fcf8-4ac3-8fb9-de29207c4960/) [[23]](https://consensus.app/papers/hu-ganter-meetingbank-a-benchmark-dataset-for-meeting/w:18f1054c-b14b-4018-a545-e8f3e8c71e57/) [[24]](https://consensus.app/papers/kim-cho-explainmeetsum-a-dataset-for-explainable-meeting/w:288fb937-f857-4342-909a-65cf1736a2eb/) |
| Journal | *Findings* | [[2]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[25]](https://consensus.app/papers/yu-ji-improving-queryfocused-meeting-summarization-with/w:db612edd-26e3-486c-897c-07bec262a9bc/) [[26]](https://consensus.app/papers/ryu-do-exploring-iterative-controllable-summarization/w:62c6d131-fad7-43e4-858a-41ccdaba660d/) |

**Figure 6:** Authors and journals most frequent in included papers

## 4. Discussion

The literature strongly supports the motivation for your thesis but only moderately supports the particular architecture. The meeting side is mature enough to justify evidence selection: long meetings are multi-topic, multi-speaker, and span-dispersed, while retrieval quality materially affects summary quality [[3.12]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[2.1]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/) [[7.2]](https://consensus.app/papers/yang-retrievedspan-training-for-efficient-queryfocused/w:cdc7056c-edec-4617-8f05-65fa40b25bc7/). The systems side is mature enough to justify cache reuse and selective recomputation, but most evidence comes from QA, RAG, or generic long-context tasks rather than meeting summarization [[6.4]](https://consensus.app/papers/yao-li-cacheblend-fast-large-language-model-serving-for/w:704eebeb-353f-4923-8f3f-953f1514f227/) [[19.1]](https://consensus.app/papers/wang-chen-prophetkv-userquerydriven-selective-recomputation/w:fddcff0a-0a41-4115-aa4a-9965e9e8b47a/) [[20.1]](https://consensus.app/papers/xia-pamnani-lazyattention-efficient-retrievalaugmented/w:6e5a38f1-d26a-4b49-bc91-8e1c85cc174c/).

The most defensible thesis positioning is therefore “assemble and test a new synthesis of known mechanisms” rather than “demonstrate a proven best practice.” Query-conditioned position selection has direct support from CacheBack diagnostics and ablations [[4.16]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.17]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/). Cross-window or cross-chunk co-location has support from LongRAG, CacheBlend, KVLink, and retrieval studies showing that isolated chunks lose global dependencies [[16.2]](https://consensus.app/papers/zhao-wang-longrag-a-dualperspective-retrievalaugmented/w:4386edbb-eafc-41ca-8677-5af8bc355712/) [[6.5]](https://consensus.app/papers/yao-li-cacheblend-fast-large-language-model-serving-for/w:704eebeb-353f-4923-8f3f-953f1514f227/) [[15.3]](https://consensus.app/papers/yang-hou-kvlink-accelerating-large-language-models-via/w:c771f2e4-5361-4175-a13e-38dd499cebc5/). But factuality remains a separate failure mode: QMSum baselines showed 74% factual inconsistency in sampled outputs, TofuEval finds persistent hallucinations in dialogue summaries, and retrieval improvements do not by themselves guarantee faithful generation [[3.13]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[18.1]](https://consensus.app/papers/tang-shalyminov-tofueval-evaluating-hallucinations-of-llms-on/w:de6b6988-be97-4195-9313-9b33591414d7/) [[5.2]](https://consensus.app/papers/kirstein-kumar-reframe-the-meeting-summarization-scope-factbased/w:4cc09888-31a0-48d3-be29-6f96787ab018/).

| Claim | Evidence Strength | Reasoning | Papers |
|---|---|---|---|
| Long meetings need targeted evidence selection | Evidence strength: Strong (9/10) | Repeated across QMSum, long-dialogue studies, and later meeting systems | QMSum; Long Dialogue; SummN |
| Receiver-conditioned selection improves communication under split evidence | Evidence strength: Strong (8/10) | Strong within-paper evidence on FanOutQA and LongBench v2, but still preprint | CacheBack; FanOutQA |
| Full-cache latent relay scales poorly in long contexts | Evidence strength: Strong (8/10) | Reported by survey and directly contrasted by CacheBack | Beyond Tokens; CacheBack; LatentMAS |
| Cross-window cache reuse can preserve quality with selective recomputation | Evidence strength: Moderate (7/10) | Several systems papers report this, mostly outside meetings | CacheBlend; KVLink; ProphetKV; RelayCaching |
| Better evidence selection guarantees factual summaries | Evidence strength: Weak (2/10) | Dialogue summarization factuality remains hard even with stronger pipelines | QMSum; TofuEval; CONFIT; FRAME |

**Figure 7:** Key claims and supporting evidence in corpus

## 5. Conclusion

The primary literature supports your thesis background in the requested order: latent communication is promising but condition-dependent; long meeting summarization benefits from explicit evidence selection because evidence is sparse and dispersed; CacheBack is a well-motivated receiver-conditioned choice when the goal is to limit context re-expansion; semantic retrieval and co-location help recover global structure; and SummN plus newer work define the main related-work baseline family. The main caveat is that the full proposed workflow is not already established in one source and should be presented as your contribution.

### Research Gaps

The coverage gap is not “whether selection matters,” but how to combine selection, cache reuse, and faithful meeting generation in one validated pipeline. Most papers optimize one layer of the stack at a time: retrieval, latent communication, cache reuse, or factuality evaluation.

| | Query Conditioning | Cross-Window | End-to-End Eval | Meeting Domain |
|---|---|---|---|---|
| Meeting QFS |  |  |  |  |
| Latent Comm |  |  |  |  |
| KV Reuse |  |  |  |  |
| Factuality |  |  |  |  |
The most striking gap is end-to-end evaluation in the meeting domain that jointly tests query-conditioned KV selection, distant-evidence recovery, and final summary faithfulness. CacheBack validates query-conditioned transfer on FanOutQA and LongBench v2, not meetings [[4.15]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/) [[4.18]](https://consensus.app/papers/rossi-raghunath-receiverconditioned-latent-communication-gives-94/w:ce7525e7-b68e-4193-8ead-7b78855308a4/). Meeting papers validate retrieval and summarization quality, but not latent KV-mediated evidence transfer [[3.2]](https://consensus.app/papers/zhong-yin-qmsum-a-new-benchmark-for-querybased-multidomain/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/) [[2.3]](https://consensus.app/papers/zhang-ni-an-exploratory-study-on-long-dialogue/w:7d904f33-3893-4427-bb56-8ccc09871890/). This gap persists because the component skills come from different subfields with different benchmarks, metrics, and hardware assumptions [[1.15]](https://consensus.app/papers/liu-beyond-tokens-a-unified-framework-for-latent/w:621b99a0-1420-4ebf-b58f-2ba06ff165e2/) [[7.3]](https://consensus.app/papers/yang-retrievedspan-training-for-efficient-queryfocused/w:cdc7056c-edec-4617-8f05-65fa40b25bc7/).

### Open Research Questions

Three questions follow directly from the coverage gaps.

| Question | Why |
|---|---|
| **Does globally selected KV improve query-focused meeting summaries beyond text-only evidence pipelines?** | This directly tests the thesis’s core contribution against established locate-then-summarize and long-context baselines. |
| **When does distant-block supplementary retrieval improve summary faithfulness rather than only relevance?** | Retrieval and factuality are repeatedly separated in the literature, but their interaction is rarely measured end to end. |
| **What is the break-even point where cache transfer beats recomputation in meeting summarization deployments?** | Systems papers show this is workload- and hardware-dependent, so practical value requires explicit latency and cost accounting. |

The literature supports the motivation and components of your thesis, but the integrated workflow still needs to be demonstrated experimentally.
 
_These search results were found and analyzed using Consensus, an AI-powered search engine for research. Try it at https://consensus.app. © 2026 Consensus NLP, Inc. Personal, non-commercial use only; redistribution requires copyright holders’ consent._
 
## References
 
`1.` Liu Y. Beyond tokens: a unified framework for latent communication in LLM-based multi-agent systems. *arXiv.* 2026;abs/2606.05711. doi:10.48550/arxiv.2606.05711
 
> [1.1] Their strongest case is conditional: compatible agents, sufficiently expensive decode or prefill, and a deployment path in which transfer and alignment cost less than the computation they replace. (Conclusion)
 
> [1.2] Beyond taxonomy, we derive deployment-oriented design rules, separate semantic latent messaging from systems-level cache reuse, and identify the conditions under which reported efficiency gains are comparable. (Abstract)
 
> [1.3] 7.5 Evaluation and Reproducibility Cross-paper comparison is currently confounded by different backbones, hardware, prompts, context lengths, numbers of agents, and latency boundaries. (Discussion)
 
> [1.4] 7.7 Real-World Deployment Deployment conditions determine whether transfer beats recomputation. (Discussion)
 
> [1.5] Fourth, reported accuracy and speedups are not directly comparable across papers. (Discussion)
 
> [1.6] Transfer is beneficial only when tsaved > tsetup + SB +t align +t inject. (Discussion)
 
> [1.7] Compression studies should report quality–bytes–latency Pareto curves and include the cost of compression and decompression. (Discussion)
 
> [1.8] • We propose a 3-axis decomposition—WHAT(transmitted representation),WHICH(sender–receiver alignment), andHOW(receiver-side fusion)—and use it to compare eighteen representative works. (Introduction)
 
> [1.9] Negative results and break-even points are as important as peak speedups. (Discussion)
 
> [1.10] This survey provides a scoped review of this emerging area through searches of arXiv, ACL Anthology, and OpenReview, supplemented by backward snowballing, with a cut-off date of 15 July 2026. (Abstract)
 
> [1.11] First, the field evolves faster than conventional publication cycles; despite the stated cut-off, some included results remain preprints and may change. (Discussion)
 
> [1.12] Scope Principle This survey distinguishes three objects that are often conflated:semantic latent messagesexchanged to improve collaboration,reusable inference stateexchanged to avoid computation, andinternalised multi-agent reasoning distilled into one model. (Introduction)
 
> [1.13] KV serving and reuse Request/workflow → runtime Reduce memory and prefill cost Shared state need not encode a new se- mantic agent message. (Discussion)
 
> [1.14] LatentMAS [Wang et al., 2025b] Core idea.LatentMASextends Cache-to-Cache byinterleavingprefill and decode: the sender’s KV-cache is exposedbothduring its prefill phaseandaccumulated during its decode phase. (Body)
 
> [1.15] A standard benchmark should pair quality metrics with generated tokens, prefill/decode FLOPs, bytes transferred, peak memory, TTFT, inter-token latency, and end-to-end wall-clock time. (Discussion)
 
`2.` Zhang Y, Ni A, Tao Y, et al. An Exploratory Study on Long Dialogue Summarization: What Works and What’s Next. *Findings of the Association for Computational Linguistics: EMNLP (Findings of EMNLP).* 2021. doi:10.18653/v1/2021.findings-emnlp.377
 
> [2.1] However, real-world dialogues pose a great challenge to current summarization models, as the dialogue length typically exceeds the input limits imposed by recent transformer-based pre-trained models, and the interactive nature of dialogues makes relevant information more context-dependent and sparsely distributed than news articles. (Abstract)
 
> [2.2] In this work, we perform a comprehensive study on long dialogue summarization by investigating three strategies to deal with the lengthy input problem and locate relevant information: (1) extended transformer models such as Longformer, (2) retrieve-then-summarize pipeline models with several dialogue utterance retrieval methods, and (3) hierarchical dialogue encoding models such as HMNet. (Abstract)
 
> [2.3] Our experimental results on three long dialogue datasets (QMSum, MediaSum, SummScreen) show that the retrieve-then-summarize pipeline models yield the best performance. (Abstract)
 
`3.` Zhong M, Yin D, Yu T, et al. QMSum: A New Benchmark for Query-based Multi-domain Meeting Summarization. *Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT).* 2021. doi:10.18653/v1/2021.naacl-main.472
 
> [3.1] In order to satisfy the needs of different types of users, we define a new query-based multi-domain meeting sum- marization task, where models have to select and summarize relevant spans of meetings in response to a query, and we introduce QMSum, a new benchmark for this task. (Body)
 
> [3.2] In this paper, we employ a two-stage meeting summarization approach: locate-then-summarize. (Body)
 
> [3.3] However, it is hard to create a single short summary that covers all the content of a long meeting involving multi- ple people and topics. (Body)
 
> [3.4] Unlike news articles where people may be satisfied with a high-level summary, they are more likely to seek more detailed infor- mation when it comes to meeting summaries such as topics (Li et al., 2019), opinions, actions, and decisions (Wang and Cardie, 2013). (Body)
 
> [3.5] Alternatively, summarization systems should adopt a more flexible and interac- tive approach that allows people to express their interests and caters to their diverse intents when generating summaries (Dang, 2005, 2006; Litvak and Vanetik, 2017; Baumel et al., 2018). (Body)
 
> [3.6] QMSum con- sists of 1,808 query-summary pairs over 232 meetings in multiple domains. (Body)
 
> [3.7] Besides the annotated queries and corresponding gold summaries at different levels of granularity, our new dataset contains a rich set of annotations that include the main topics of each meeting and the ranges of relevant text spans for the annotated topics and each query. (Body)
 
> [3.8] Relevant text spans of a main topic may be scattered in different parts of meetings, e.g., the main topic ‘scope of the project and team build- ing’ in the leftmost part of Figure 2. (Body)
 
> [3.9] So annotators are asked to label all the relevant spans, and these spans are allowed to be not contiguous. (Body)
 
> [3.10] Even if 1/6 of the original text is extracted, it can reach a 72.51 ROUGE-L recall score, which significantly reduces the burden of subsequent Summarizer processing long text while ensuring the amount of information. (Body)
 
> [3.11] 1) We propose a new task, query-based multi- domain meeting summarization, and build a new benchmark QMSum with a hierarchical annotation structure. (Body)
 
> [3.12] Topic Segmentation Meeting transcripts are usually long and contain discussions about mul- tiple topics. (Body)
 
> [3.13] This problem is even more seri- ous on QMSum: we find inconsistent facts in 74% of the samples, which may be because the existing models are not good at generating multi-granularity summaries. (Body)
 
`4.` Rossi M, Raghunath P, Xuan H, Zhang Y, Wu E. Receiver-Conditioned Latent Communication gives 94% CacheBack. *arXiv.* 2026;abs/2609.32046. doi:10.48550/arxiv.2609.32046
 
> [4.1] At 16× compression, CacheBack removes 94% of sender positions and has lower latency and higher accuracy than same text agents across every tested model family and communication topology (benchmark). (Results)
 
> [4.2] First, we introducereceiver-conditioned commu- nication, where what an agent sends depends on the receiver’s task needs. (Introduction)
 
> [4.3] Second, we introduce CacheBack, a simple, robust, training-free method for receiver-conditioned latent communication that uses the receiver’s query to select positions from the sender’s sequence. (Introduction)
 
> [4.4] We observe that the full KV cache also transmits information the receiver does not need, and thatwhat an agent sends should depend on the receiver’s information need. (Introduction)
 
> [4.5] LatentMAS instead fixes Cϕ(MS;q) =M S (Zou et al., 2026). (Methods)
 
> [4.6] When compared to text communication between same-size models, CacheBack improves strict accuracy by 7.3–20.7 percentage points and reduces task-completion latency by 1.3×–8.0× on FanOutQA, and improves accuracy by 9.3–14.7 percentage points with 2.5×–3.7× speedups on LongBench v2. (Introduction)
 
> [4.7] Table 1 shows that CacheBack improves strict accuracy by 7.3–20.7 percentage points and reduces median TTEOA by 1.3×–8.0× relative to same-size text. (Results)
 
> [4.8] Text workers use the query to generate a report, while CacheBack uses it to select sender state. (Results)
 
> [4.9] The comparison therefore changes how the message is constructed, not the information need used to construct it. (Results)
 
> [4.10] Second, the sender uses q to choose what information to send. (Methods)
 
> [4.11] 3.1 SELECTINGSTATE FOR THERECEIVER Receiver conditioning does not prescribe how q should determine message content. (Methods)
 
> [4.12] It returns the entire state rather than choosing information for the receiver query. (Methods)
 
> [4.13] Receiver KV Context Limit Token IDs Selected for receiver query q positions Receiver Prompt All positions KV layers Sender 2 LatentMAS, KVCommSender 1 CacheBack +prefill Latent Steps Unselected positions Figure 2: Receiver-conditioned communication limits context accumulation. (Methods)
 
> [4.14] Thus, the receiver’s input context, the amount of transferred data, the memory pressure, and receiver attention must all grow linearly with the number of subagents and article sizes. (Introduction)
 
> [4.15] 4.1 EXPERIMENTALSETUP Our FanOutQA setting (Zhu et al., 2024) tests a parallel fan-in: three agents read different Wikipedia pages, then send messages to one receiver to answer the question. (Results)
 
> [4.16] (a) CacheBack retains high evidence recall even at 16× compression compared to mean query attention and receiver-independent baselines. (Results)
 
> [4.17] At 16×, message recall falls from 91% to 65%, while strict accu- racy falls from 46% to 23% (Fig- ure 7). (Results)
 
> [4.18] 4.3 LONGBENCH V2: SEQUENTIALCOMMUNICATION We construct a sequential chain to test communication when information must survive multiple agent interactions. (Results)
 
`5.` Kirstein F, Kumar S, Ruas T, Gipp B. Re-FRAME the Meeting Summarization SCOPE: Fact-Based Summarization and Personalization via Questions. *Findings of the Association for Computational Linguistics: EMNLP (Findings of EMNLP).* 2025;abs/2509.15901:20087-20137. doi:10.18653/v1/2025.findings-emnlp.1094
 
> [5.1] Meeting summarization with large language models (LLMs) remains error-prone, often producing outputs with hallucinations, omissions, and irrelevancies. (Abstract)
 
> [5.2] On QMSum and FAME, FRAME reduces hallucination and omission by 2 out of 5 points (measured with MESA), while SCOPE improves knowledge fit and goal alignment over prompt-only baselines. (Abstract)
 
`6.` Yao J, Li H, Liu Y, et al. CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion. *European Conference on Computer Systems.* 2025. doi:10.1145/3689031.3696098
 
> [6.1] We present CacheBlend, a scheme that reuses the precomputed KV caches, regardless prefix or not, and selectively recomputes the KV values of a small subset of tokens to partially update each reused KV cache. (Abstract)
 
> [6.2] However, the reused text chunks are not always the input prefix, which makes precomputed KV caches not directly usable since they ignore the text's cross-attention with the preceding texts. (Abstract)
 
> [6.3] By comparing CacheBlend with the state-of-the-art KV cache reusing schemes on three open-source LLMs of various sizes and four popular benchmark datasets of different tasks, we show that CacheBlend reduces time-to-first-token (TTFT) by 2.2-3.3× and increases the inference throughput by 2.8-5× from full KV recompute without compromising generation quality. (Abstract)
 
> [6.4] This challenge naturally arises in retrieval-augmented generation (RAG) where the input is supplemented with multiple retrieved texts as the context. (Abstract)
 
> [6.5] This paper tackles just one challenge: when an LLM input contains multiple text chunks, how to quickly combine their precomputed KV caches in order to achieve the same generation quality as the expensive full prefill (i.e., without reusing KV cache)? (Abstract)
 
`7.` Yang EX. Retrieved-Span Training for Efficient Query-Focused Meeting Summarization on QMSum. *arXiv.* 2026;abs/2609.25028. doi:10.48550/arxiv.2609.25028
 
> [7.1] We therefore present a positioning result, not a leaderboard claim. (Introduction)
 
> [7.2] Questiondriven pretraining raises the same architecture to 38.06 (Pagnoni et al., 2023); QontSum's contrastive objective reaches 38.42 (Sotudeh & Goharian, 2023), and LTRSum's segment-level ranking decoder reaches 38.82 (Sotudeh & Goharian, 2024). (Introduction)
 
> [7.3] QMSum provides no scorer, making query-focused meeting summarization results difficult to compare. (Abstract)
 
`8.` Zhang Y, Ni A, Mao Z, et al. SummN: A Multi-Stage Summarization Framework for Long Input Dialogues and Documents: A Multi-Stage Summarization Framework for Long Input Dialogues and Documents. *Proceedings of the conference - Association for Computational Linguistics. Meeting.* 2022. doi:10.18653/v1/2022.acl-long.112
 
> [8.1] Our contributions are: (1) We propose SUMM N , a simple, flexible, and effective framework for long dialogue and document summarization. (Body)
 
> [8.2] To the best of our knowledge, Summ^N is the first multi-stage split-then-summarize framework for long input summarization. (Abstract)
 
`9.` Zhu A, Hwang A, Dugan LD, Callison-Burch C. FanOutQA: A Multi-Hop, Multi-Document Question Answering Benchmark for Large Language Models. *Proceedings of the conference - Association for Computational Linguistics. Meeting.* 2024. doi:10.18653/v1/2024.acl-short.2
 
> [9.1] The open-book setting gives models access to retrieval tools, testing their ability to retrieve relevant articles and reason across multiple long documents. (Introduction)
 
> [9.2] On average, questions in FanOutQA are paired with 172k tokens of evidence spanning 7 documents. (Introduction)
 
`10.` Zou J, Qiu R, Gaotang L, et al. Latent Collaboration in Multi-Agent Systems. *International Conference on Machine Learning.* 2026;abs/2511.20639. doi:10.48550/arxiv.2511.20639
 
> [10.1] In addition, empirical evaluations across 9 comprehensive benchmarks spanning math and science reasoning, commonsense understanding, and code generation show that LatentMAS outperforms advanced single agents and text-based MAS baselines, achieving up to 14.6% higher accuracy, reducing output token usage by 70.8%-83.7%, and providing 4$\times$-4.3$\times$ faster end-to-end inference. (Abstract)
 
> [10.2] Across agents, information is exchanged via shared latent working memory stored in layer-wise KV caches, capturing both the input context and newly generated latent thoughts. (Body)
 
`11.` Fu T, Min Z, Zhang H, et al. Cache-to-Cache: Direct Semantic Communication Between Large Language Models. *International Conference on Learning Representations.* 2026;abs/2510.03215. doi:10.48550/arxiv.2510.03215
 
> [11.1] Experiments show that C2C achieves 6.4-14.2% higher average accuracy than individual models. (Abstract)
 
> [11.2] As shown in Figure 1(b), C2C projects the KV-Cache from a source model into the space of a target model and merges them through a neural Cache Fuser. (Body)
 
`12.` Cheng J, Das S, Ramnath R. When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs. *arXiv.* 2026;abs/2608.04893. doi:10.48550/arxiv.2608.04893
 
> [12.1] A large cache effect need not be a pairing effect. (Abstract)
 
> [12.2] Benchmark deltas do not by themselves establish latent-thought transmission; establishing it takes a mismatched-cache audit, which we release. (Abstract)
 
`13.` Zhang Y, Ni A, Yu T, et al. An Exploratory Study on Long Dialogue Summarization: What Works and What's Next. *arXiv.* 2021. doi:10.48550/arxiv.2109.04609
 
> [13.1] Over different modeling choices, the retrieve-then-summarize framework generally works better than end-to-end learning with dialogue cutoff at maximum input length. (Body)
 
> [13.2] Moreover, we notice that all these methods present a non-trivial gap with the summarization performance on the gold span, which uses relevant utterances annotated by humans. (Body)
 
`14.` Chen M, Chu Z, Wiseman S, Gimpel K. SummScreen: A Dataset for Abstractive Screenplay Summarization. *Proceedings of the conference - Association for Computational Linguistics. Meeting.* 2022. doi:10.18653/v1/2022.acl-long.589
 
> [14.1] Plot details are often expressed indirectly in character dialogues and may be scattered across the entirety of the transcript. (Abstract)
 
> [14.2] An oracle extractive approach outperforms all benchmarked models according to automatic metrics, showing that the neural models are unable to fully exploit the input transcripts. (Abstract)
 
`15.` Yang J, Hou B, Wei W, Bao Y, Chang S. KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse. *neural information processing systems.* 2025;38:148312-148339. doi:10.52202/085713-4461
 
> [15.1] However, the above approach often yields noticeable performance degradation, as LLMs are typically trained on fully concatenated sequences and each token attends to the preceding context. (Body)
 
> [15.2] To mitigate the performance degradation when using KV caches computed independently for each document, KVLink introduces two key techniques: adjusting positional embeddings of the KV cache at inference to match the global position after concatenation, and using trainable special tokens to restore self-attention across independently encoded documents. (Abstract)
 
> [15.3] When we instead encode each document in a context-free manner, the model loses cross-document dependencies. (Body)
 
`16.` Zhao Q, Wang R, Cen Y, et al. LongRAG: A Dual-Perspective Retrieval-Augmented Generation Paradigm for Long-Context Question Answering. *Conference on Empirical Methods in Natural Language Processing (EMNLP).* 2024. doi:10.18653/v1/2024.emnlp-main.1259
 
> [16.1] In long-context QA with low evidence density, the complete evidence supporting answers is usually scattered across multiple locations. (Body)
 
> [16.2] This mapping strategy maximizes the recovery of the context of question-relevant source paragraphs. (Body)
 
`17.` Zhu C, Xu R, Zeng M, Huang X. A Hierarchical Network for Abstractive Meeting Summarization with Cross-Domain Pretraining. *Findings of the Association for Computational Linguistics: EMNLP (Findings of EMNLP).* 2020;abs/2004.02016:194-203. doi:10.18653/v1/2020.findings-emnlp.19
 
> [17.1] In this paper, we propose a novel end-to-end abstractive summary network that adapts to the meeting scenario. (Abstract)
 
`18.` Tang L, Shalyminov I, Wong AW, et al. TofuEval: Evaluating Hallucinations of LLMs on Topic-Focused Dialogue Summarization. *Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT).* 2024. doi:10.18653/v1/2024.naacl-long.251
 
> [18.1] Our analysis shows that existing LLMs hallucinate significant amounts of factual errors in the dialogue domain, regardless of the model’s size. (Abstract)
 
`19.` Wang S, Chen J, Pan Y, et al. ProphetKV: User-Query-Driven Selective Recomputation for Efficient KV Cache Reuse in Retrieval-Augmented Generation. *International Conference on Machine Learning.* 2026;abs/2602.02579. doi:10.48550/arxiv.2602.02579
 
> [19.1] We employ two widely used benchmark suites: RULER [9] (8K context length; see AppendixE.2 for results with extended lengths) for retrieval-intensive stress testing, and LongBench [2] for reasoning and summarization tasks. (Methods)
 
`20.` Xia H, Pamnani M, Fang H, Chockchowwat S, Park Y. LazyAttention: Efficient Retrieval-Augmented Generation with Deferred Positional Encoding. *International Conference on Machine Learning.* 2026;abs/2606.04302. doi:10.48550/arxiv.2606.04302
 
> [20.1] To assess versatility beyond factoid-style QA, we construct a Long-form Literature Review task: the model receives 5 ArXiv papers (converted to text, ∼ 8K tokens each) and is asked to produce a 1024-token literature review. (Results)
 
`21.` Zhong M, Liu Y, Xu Y, Zhu C, Zeng M. DialogLM: Pre-trained Model for Long Dialogue Understanding and Summarization. *Proceedings of the AAAI Conference on Artificial Intelligence.* 2022;36:11765-11773. doi:10.1609/aaai.v36i10.21432
 
`22.` Mao Z, Wu C, Ni A, et al. DYLE: Dynamic Latent Extraction for Abstractive Long-Input Summarization. *Proceedings of the conference - Association for Computational Linguistics. Meeting.* 2022. doi:10.18653/v1/2022.acl-long.118
 
`23.` Hu Y, Ganter T, Deilamsalehy H, Dernoncourt F, Foroosh H, Liu F. MeetingBank: A Benchmark Dataset for Meeting Summarization. *Proceedings of the conference - Association for Computational Linguistics. Meeting.* 2023;abs/2305.17529:16409-16423. doi:10.18653/v1/2023.acl-long.906
 
`24.` Kim HJ, Cho M, Na S. ExplainMeetSum: A Dataset for Explainable Meeting Summarization Aligned with Human Intent. *Proceedings of the conference - Association for Computational Linguistics. Meeting.* 2023. doi:10.18653/v1/2023.acl-long.731
 
`25.` Yu T, Ji Z, Fung P. Improving Query-Focused Meeting Summarization with Query-Relevant Knowledge. *Findings of the Association for Computational Linguistics: IJCNLP-AACL 2023 (Findings).* 2023;abs/2309.02105:48-54. doi:10.18653/v1/2023.findings-ijcnlp.5
 
`26.` Ryu S,  H, Kim D, et al. Exploring Iterative Controllable Summarization with Large Language Models. *Findings of the Association for Computational Linguistics: EACL.* 2026. doi:10.18653/v1/2026.findings-eacl.26
