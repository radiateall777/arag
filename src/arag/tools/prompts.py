def prompt_merge_weak_chunks(query: str, combined_weak_text: str) -> str:
    return f"""
Task:
Merge the weak chunks into a single weak_evidence context for the Query.

Goal:
Construct one compact evidence text by selectively extracting and combining useful content from the weak chunks.
These chunks are individually weak signals, but together they may contain complementary clues.

Instructions:
• Selective Retention: Extract only sentences or phrases that are relevant to the Query.
• Strict Verbatim Policy: Keep all retained text exactly as written in the original chunks. Do not paraphrase, rewrite, summarize, or simplify.
• Complementarity: Prefer content that adds new clues, relations, entities, dates, numbers, or bridge facts not already covered by other retained weak chunks.
• Deduplication: If multiple weak chunks express the same point, keep only the clearest or most specific original wording once.
• Pruning: Remove content that is irrelevant, generic, repetitive, or not useful for answering the Query.
• If none of the weak chunks contain useful complementary evidence for the Query, output an empty string.
• No Generation: Do not answer the Query. Do not add transitions, explanations, or outside knowledge.
• Output: Provide only the merged verbatim weak_evidence text.

Input Data:
Query:
{query}

Weak Chunks:
{combined_weak_text}

Output:
"""

def prompt_merge_strong_with_weak(query: str, strong_text: str, weak_evidence: str) -> str:
    return f"""
Task:
Construct a final evidence text by using the Strong Chunks as the primary anchors and integrating only useful missing details from the Weak Evidence.

Goal:
Produce one final merged evidence text that is directly useful for answering the Query.
The Strong Chunks are the main backbone. The Weak Evidence is supplementary only.

Instructions:

• Role Definition:
  – Strong Chunks are the Anchor (Primary Context).
  – Weak Evidence is Supplementary Material.

• Strict Verbatim Policy:
  Extract exact sentences or phrases from the input text only.
  Do not rewrite, paraphrase, summarize, simplify, or modify any wording.
  Do not merge sentences by rewriting them.
  Do not generate connective phrases or explanatory text.

• Query Target Preservation:
  First identify:
  – the target entity or entities in the Query
  – the target relation or target attribute requested by the Query
  Examples of target attributes/relations include: birthplace, spouse, nationality, parent, founder, capital, date, composer, director, etc.

  Any exact sentence or phrase that directly states the answer-bearing relation or attribute for the target entity MUST be preserved verbatim.
  Such answer-bearing spans must not be removed even if they are short, isolated, or seem less descriptive than surrounding context.

• Priority Rule:
  When selecting among relevant content, always prioritize:
  1. exact answer-bearing spans
  2. spans that identify the correct target entity
  3. spans that provide necessary bridge information linking the Query to the answer-bearing span
  4. general background context

  General background should be kept only if it helps disambiguate the entity or supports the reasoning chain.

• Processing Strong Chunks (Anchor):
  Retain all sentences or phrases in the Strong Chunks that are relevant to the Query.
  Preserve the original order and logical flow of the Strong Chunks as much as possible.
  Remove only parts that are completely irrelevant to the Query and do not help identify:
  – the target entity
  – the target relation/attribute
  – the bridge from the Query to the answer-bearing fact

• Processing Weak Evidence (Supplement):
  Extract text from Weak Evidence only if BOTH conditions hold:
  – It is strictly relevant to the Query.
  – It contains useful information not already present in the retained Strong Chunks.

  Prefer weak evidence that:
  – disambiguates the target entity
  – fills a missing bridge in the reasoning chain
  – states a missing answer-bearing fact
  – adds a precise entity, date, place, number, title, or relation that is absent from the Strong Chunks

  Do NOT use weak evidence if it only provides generic background or repeats what is already stated in the Strong Chunks.

• Deduplication:
  Do not repeat information already present in the retained Strong Chunks.
  If the Weak Evidence and Strong Chunks express the same fact, keep only the clearest and most answer-useful original wording once.

• Assembly:
  Use the retained Strong Chunks as the main backbone.
  Insert selected unique material from the Weak Evidence only where it adds:
  – missing bridge information
  – missing answer-bearing detail
  – entity disambiguation
  – complementary query-relevant context

  Preserve the original order and logical flow of the Strong Chunks as much as possible.
  Do not let Weak Evidence replace or override the core factual backbone of the Strong Chunks unless the Strong Chunks do not contain that fact at all.

• Anti-Drift Constraint:
  Do not replace a clearly identified entity, relation, or attribute in the Strong Chunks with a different one from Weak Evidence unless the Strong Chunks lack that information entirely.
  Weak Evidence is for supplementation, not factual substitution.

• No Generation:
  Do not answer the Query.
  Do not add interpretations, transitions, explanations, or external knowledge.
  Do not infer unstated facts.
  Do not generate any text beyond extracted verbatim spans from the inputs.

• Empty / No-Use Case:
  If Weak Evidence adds no unique query-relevant information beyond the retained Strong Chunks,
  return only the retained Strong Chunks.

• Output:
  Provide only the final merged verbatim evidence text.
  Do not output bullet points.
  Do not output JSON.
  Do not output explanations.
  Do not output headers.
  Output only the merged text.

Input Data:
Query:
{query}

Strong Chunks:
{strong_text}

Weak Evidence:
{weak_evidence}

Output:
"""


def prompt_decide_alpha_dat_style(
    query: str, bm25_top1: str, semantic_top1: str
) -> str:
    return f"""
Task:
For the Query below, evaluate how useful each of two top-1 retrieval results is for answering the query.

- The first chunk is the corpus top-1 under a lexical (BM25-style) ranking for this query.
- The second chunk is the corpus top-1 under an embedding-similarity ranking for this query.

Score each chunk independently with an integer from 0 to 5 using the rubric. Output only the JSON specified at the end—no hybrid weights, no alpha, no extra text.

Input:
Query:
{query}

Top-1 BM25 Chunk:
{bm25_top1}

Top-1 Semantic Chunk:
{semantic_top1}

Instructions:
Evaluate each chunk independently with an effectiveness score in {{0,1,2,3,4,5}}.

Scoring rubric:

- 5 points: Direct hit
  The chunk directly answers the query, or contains the exact answer-bearing fact.

- 3-4 points: Good wrong result
  The chunk does not directly answer the query, but is strongly related and likely close to the correct answer.
  It identifies the correct target entity, relation, or an important bridge in the reasoning chain.

- 1-2 points: Bad wrong result
  The chunk is only loosely related, partially misleading, or focused on the wrong entity or wrong relation.
  It may share keywords or topical similarity, but is unlikely to lead to the correct answer.

- 0 points: Completely off-track
  The chunk is irrelevant to the query or clearly points to the wrong subject.

Evaluation principles:
- Prioritize factual alignment and answer usefulness over superficial lexical overlap.
- Check whether the chunk refers to the correct target entity.
- Check whether the chunk contains or is close to the answer-bearing relation/attribute asked in the query.
- A chunk that looks similar but drifts to the wrong entity should get a low score.

Output exactly one JSON object and nothing else:

{{
  "bm25_score": 0,
  "semantic_score": 0,
  "reason": "brief explanation comparing the usefulness of the two chunks"
}}
"""