# OpenPriorArt product and research strategy
Date: 2026-12-03

## Objective
Develop an independently implemented open-source patent intelligence platform that can eventually outperform IPRally on matched, independently assessed tasks. Feature parity, retrieval quality, cost, coverage and workflow reliability are separate objectives. No claim of superiority until comparative evidence exists.

Public competitor references (accessed 2026-12-03):
- https://www.iprally.com/product
- https://www.iprally.com/patent-search
- https://www.iprally.com/intelligence
- https://help.iprally.com/en/articles/13104548-smart-search
- https://help.iprally.com/en/articles/16350152-iprally-agents-overview

## Product pillars
| Pillar | Work packages | Acceptance evidence |
| --- | --- | --- |
| Search | Prior art, invalidity, FTO, multilingual hybrid retrieval, agents, claim charts, non-patent literature | Temporally eligible family-level Recall@K/nDCG, judged evidence precision and recall, task time, coverage, cost |
| Intelligence | Competitive intelligence, portfolio analysis, technology landscapes, visualization, classification, monitoring | Audited entity resolution, portfolio count accuracy, event freshness, cluster quality and analyst task completion |
| Protection | Drafting, Smart IDF, office action support, source-linked amendments | Expert-reviewed claim support, antecedent basis, citation correctness, jurisdiction-specific requirements, revision traceability |
| Vision | Image-to-text retrieval, direct drawing retrieval, diagram graph extraction, multimodal query fusion | Paired image/document retrieval, cross-family relevance judgments, robustness to crops/rotation/annotation, evidence fidelity |

Vision is a dedicated research module and shared capability, not a replacement for the three core commercial pillars. Connect and Agents remain shared service/workflow layers. Graph is a shared intelligence layer, not a substitute for evidence.

## Shared architecture
Source archives -> versioned publications, families, citations, technical text, legal events, parties (where permitted), drawings -> lexical/dense/visual indexes and typed graph -> retrieval and evidence service -> product workflows. Retain source record identity and provenance; canonical entity resolution is separate. Use explicit coverage indicators and dates. Treat missing status or evidence as unknown.

## Vision first implementation plan
1. Inspect actual EP weekly archive inventory for drawing formats, figure identifiers and publication links; no bulk extraction until sample verified.
2. Build small locally processed image-to-text baseline using a pinned open-weight vision-language model after license and hardware checks. Use invented or already public figures only. Generate editable technical features with uncertainty; send descriptions into existing patent search.
3. Build direct image embeddings on verified public drawing samples. Compare visual-only, text-only and fused search with family-grouped splits. Do not equate visual similarity with technical disclosure.
4. Extract drawing component labels and relations with supporting regions and cross-links to specification passages. Require independently judged evidence.

## Comparative evaluation
Freeze corpora, publication-date cutoff, task definitions, adjudication and query budgets before comparison. DAPFAM has already been used for exploratory tuning; do not describe a subsequent split as a completely untouched external benchmark. Obtain fresh examiner-derived and independently judged test tasks, with family/time separation from training. Include uncertainty estimates and failure analyses. Compare competitor outputs only through authorized access and terms; no scraping private services or copying proprietary implementation.

Proposed research gates, not achievements:
- 10 million normalized source records; 1 million searchable representations; track abstract/claim/drawing coverage separately.
- Improve upon existing exploratory DAPFAM nDCG@100 0.346124; target >0.40 on that protocol as an engineering milestone, then validate on external held-out data.
- Vision prototype with provenance-linked output, judged retrieval, and an ablation against text-only retrieval.
- FTO and invalidity require dated, jurisdiction-specific evidence, verified legal status and professional review.
- Protection must not invent citations or unsupported amendments; confidential material stays in an appropriately authorized, isolated environment. No automatic filing or legal conclusions.

## Execution priorities
1. Roihu CPU: bounded worldwide acquisition, validation and backup; full-text and drawings sample inspection; graph/entity resolution.
2. Roihu GPU: real-data indexing, supervised retrieval pilot, evidence benchmark, then Vision pilot in a separately bounded run.
3. LUMI: pretrained encoder and distributed mechanics verified; real-data training after project and license eligibility confirmation. No confidential inventions or personal patent datasets transferred without authorization.
4. Product: private research UI first, reusable interfaces, audit trails, exports and eventually separately funded/authorized commercial hosting.

No new production features are implemented by this strategy document. Estimates and targets are planning decisions, not competitor performance claims.
