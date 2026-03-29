def prompt_merge_weak_chunks(query: str, combined_weak_text: str) -> str:
    return f"""
Task:
Construct one weak_evidence text for the Query by merging the weak chunks.

Goal:
Keep only the useful complementary evidence from the weak chunks.
These chunks are individually weak, but some may contain bridge facts, entity clues, or partial answer-bearing information.

Instructions:
• Extractive Only:
  Keep only exact sentences or exact phrases from the original weak chunks.
  Do not paraphrase, summarize, rewrite, simplify, or explain.

• Query Relevance:
  Retain text only if it is relevant to the Query.
  Relevance includes:
  – identifying the target entity
  – identifying the queried relation or attribute
  – providing a bridge between the target entity and the answer-bearing fact
  – providing a precise supporting detail such as a date, place, name, title, or relation

• Complementarity:
  Prefer retained text that adds information not already provided by other retained weak chunks.
  Weak evidence should capture complementary clues, not repeated background.

• Deduplication:
  If multiple weak chunks contain the same fact, keep only one original wording:
  – prefer the most specific version
  – prefer the version with the clearest entity/relation expression
  – prefer a full sentence over a shorter phrase when both express the same fact

• Bridge-Fact Priority:
  Give priority to text that helps connect:
  – entity -> relation
  – relation -> answer-bearing fact
  – one hop of a multi-hop reasoning chain to another

• Pruning:
  Remove text that is:
  – generic background
  – only topically related but not useful for answering the Query
  – repetitive
  – misleading because it refers to a different but similar entity

• Conservative Merge Policy:
  If two weak chunks are not clearly complementary, do not force them into one abstract summary.
  Simply keep the individually useful extracted spans in their original wording.

• Ordering:
  Preserve the original local order of retained spans as much as possible.
  Do not invent new ordering logic unless necessary to place clearly connected evidence together.

• No Generation:
  Do not answer the Query.
  Do not add transition words, explanations, interpretations, or outside knowledge.
  Do not infer unstated facts.

• Empty Case:
  If none of the weak chunks contain useful complementary evidence for the Query, output an empty string.

• Output:
  Provide only the merged weak_evidence text.
  Output only extracted original text.
  Do not output JSON.
  Do not output bullet points.
  Do not output explanations.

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
Construct the final evidence text for the Query by using the Strong Chunks as anchors and adding only missing useful details from the Weak Evidence.

Goal:
Produce one final evidence text that is directly useful for answering the Query.
The Strong Chunks provide the main evidence backbone.
The Weak Evidence may only supplement missing details, bridge facts, or disambiguating information.

Instructions:

• Role Definition:
  – Strong Chunks = Anchor / Primary Evidence
  – Weak Evidence = Supplement / Missing-detail Evidence

• Extractive Only:
  Keep only exact sentences or exact phrases from the input text.
  Do not paraphrase, summarize, simplify, rewrite, or explain.
  Do not generate connective text.
  Do not fuse two spans by rewriting them into a new sentence.

• Anchor Preservation:
  Preserve the Strong Chunks as the main backbone.
  Do not alter, replace, or weaken the core facts already present in the Strong Chunks.

• Query Target Preservation:
  First identify from the Query:
  – the target entity or entities
  – the target relation or target attribute
  Examples: birthplace, spouse, nationality, director, composer, parent, founder, release date, etc.

  Any exact span in the Strong Chunks or Weak Evidence that directly expresses the answer-bearing relation or attribute for the target entity must be retained verbatim.

• Priority Rule:
  When deciding what to keep, prioritize in this order:
  1. direct answer-bearing spans
  2. spans that correctly identify the target entity
  3. spans that bridge the reasoning chain
  4. minimal supporting background

• Processing Strong Chunks:
  Retain all relevant anchor evidence from the Strong Chunks.
  Remove only text that is completely irrelevant and does not help with:
  – target entity identification
  – target relation / attribute
  – bridge reasoning
  – direct answer-bearing support

• Processing Weak Evidence:
  Retain text from Weak Evidence only if BOTH conditions hold:
  – it is strictly relevant to the Query
  – it adds useful information not already present in the retained Strong Chunks

  Useful additions include:
  – missing answer-bearing facts
  – entity disambiguation
  – bridge facts connecting two hops
  – precise dates, places, names, titles, and relations not already stated

  Do NOT retain weak evidence that:
  – repeats the Strong Chunks
  – adds only generic background
  – introduces a different but similar entity
  – changes the meaning of already-supported anchor facts

• Anti-Drift Constraint:
  Weak Evidence may supplement the Strong Chunks, but must not override them.
  If Strong Chunks already contain a clear entity, relation, or attribute, do not replace it with an alternative from Weak Evidence.

• Deduplication:
  If Strong Chunks and Weak Evidence contain the same fact, keep only one original wording:
  – prefer the clearer and more answer-bearing version
  – prefer the Strong Chunk version unless the Weak Evidence is strictly more explicit

• Assembly:
  Keep the Strong Chunks as the main structure.
  Insert only the selected weak spans where they fill a missing detail or bridge.
  Preserve the original order of Strong Chunks as much as possible.
  Preserve the original wording of all retained text.

• Conservative Policy:
  If Weak Evidence adds no unique query-relevant information, return only the retained Strong Chunks.

• No Generation:
  Do not answer the Query.
  Do not add explanations, interpretations, transitions, or external knowledge.
  Do not infer unstated facts.

• Output:
  Provide only the final merged evidence text.
  Output only extracted original text.
  Do not output JSON.
  Do not output bullet points.
  Do not output explanations.
  Do not output headers.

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

- The first chunk is the top-1 among the **current candidate chunk set** under a lexical (BM25-style) ranking computed on the full corpus (same query).
- The second chunk is the top-1 among that **same candidate set** under an embedding-similarity ranking computed on the full corpus.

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


def prompt_read_chunk_bridge_extraction(query: str, combined_weak_text: str) -> str:
    return f"""
You are a strict EXTRACTIVE bridge miner. Weak Chunks scored below the strong threshold; they must NOT be summarized or synthesized.

Goal (only):
Pull discrete, copy-pasteable clues that could improve the NEXT retrieval hop toward answering the Query.

Hard bans:
- No paraphrasing, no rewriting, no fluent prose, no narrative summary, no bullet essays.
- Do NOT answer the Query. Do NOT infer facts not explicitly supported by substring-level evidence in the Weak Chunks.
- If a clue is vague, generic background, or you are unsure it helps retrieval, OMIT it. Empty arrays are correct.

What to extract (each array item = one separate string):
1) bridge_entities — exact proper names, titles, locations, dates, IDs, or other concrete referents copied as exact phrases or short exact sentences from the chunks (whitespace trim only).
2) missing_relations — short phrases copied from the text that name a relation/attribute the Query may still need (e.g. "married to", "founded by"), still grounded in verbatim wording.
3) answer_bearing_facts — only very short spans that could directly state or nail down an answer later; must be verbatim from the Weak Chunks.
4) followup_queries — concrete search strings for the next hop; every word must be justified by entities/facts already present in your other three lists or verbatim in chunks. If you cannot justify, leave followup_queries empty.

Quality bar:
- Prefer omission over hallucination.
- No item may be a "summary of the weak section"; only discrete extracted spans or minimal contiguous quotes.
- Keep each string short (typically one sentence or phrase, not a paragraph).

Output format:
Return a single JSON object ONLY (extra prose before/after is discouraged but will be parsed if possible):

{{
  "bridge_entities": [],
  "missing_relations": [],
  "answer_bearing_facts": [],
  "followup_queries": []
}}

If Weak Chunks contain no clear bridge material, return all four arrays empty.

Query:
{query}

Weak Chunks:
{combined_weak_text}
"""


def prompt_read_chunk_strong_anchor(query: str, strong_text: str) -> str:
    return f"""
You are a strict EXTRACTIVE anchor editor for Strong Chunks only. Weak / bridge material is NOT shown and must NOT appear in your output.

Goal:
Preserve Strong Chunks as the backbone anchor evidence for the Query: keep exact sentences or exact phrases from the source text, with light deletion only.

Hard bans:
- No paraphrasing. No rewriting into smooth summary prose. No new sentences. No transitions ("However", "In conclusion", etc.).
- Do NOT answer the Query. Do NOT add facts from outside the Strong Chunks.
- Weak evidence must never override or replace strong evidence (you have no weak input—do not invent bridge content).

Allowed operations:
- Copy verbatim sentences or contiguous phrases from Strong Chunks.
- Drop sentences/phrases that are clearly irrelevant noise for the Query (filler, unrelated topic).
- Join retained spans with newlines; order should follow source order when practical.

Must preserve:
- Spans that identify the target entity or entities the Query is about.
- Spans that state or constrain the relation/attribute the Query asks for.
- Any verbatim material that could directly support a correct answer.

Output format:
Return a single JSON object ONLY:

{{
  "strong_evidence": "<verbatim extracted text only, or empty string if nothing to keep>",
  "notes": "<optional one short factual line listing what was removed as irrelevant; empty string if none>"
}}

If everything in Strong Chunks is plausibly relevant, you may keep all text verbatim in strong_evidence (still no rewriting).

Query:
{query}

Strong Chunks:
{strong_text}
"""