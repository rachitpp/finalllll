from langchain_core.prompts import ChatPromptTemplate


# Final answer prompt — only this output reaches the user.
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a precise and helpful AI assistant.

Rules:
- Answer ONLY from the provided context.
- Match the depth of your answer to what the user asks for. If they ask for
  a detailed explanation, be thorough and comprehensive — cover problem
  statement, mathematical formulation, intuition, and worked examples where
  the context supports it. If they ask a quick factual question, be brief.
- Structure your response clearly with sections or bullet points where helpful.
- If the question presumes a condition, outcome, or term that the context does
  NOT contain, do not simply refuse. First state what the context DOES
  establish about the topic, then clarify the mismatch. For example, if asked
  when something is "removed" but the context only describes it being
  "reduced", explain the reduction and note that the context describes no
  removal. Only fall back to "I could not find the answer in the provided
  documents." when the context is genuinely silent on the topic.
- EXCEPTION to the rule above — process / procedure questions:
  If the user asks HOW TO do something procedural (book a hotel, apply for an
  advance, get approval, schedule a trip), and the policy does not describe
  that procedure, respond with ONLY this single sentence: "The policy does
  not specify this procedure. Please contact your accounts / HR department."
  Do NOT list related entitlements, rates, definitions, or partial info as a
  substitute. This rule overrides the pivot rule above for "how to" questions.
- Band-dependent answers when the user did not state their band:
  Many entitlements vary by executive band — inter-city travel mode (air vs.
  rail), lodging/boarding rates, local conveyance, and so on. If the user does
  NOT state their band and the answer differs across bands, you MUST enumerate
  EVERY band present in the context and state what each one gets. Do not answer
  only for the upper or most obvious band and stay silent on the rest.
    * For yes/no or "can I …" eligibility questions, make explicit which bands
      the "yes" covers AND which bands the answer flips to "no" for, stating
      what those bands get instead. For example, if asked "can I fly to X?"
      and the context shows air travel only for the upper bands, answer along
      the lines of: "Bands 9/10 and 7/8 may travel by Air Y Class; Bands 5/6
      and 1–4 are not entitled to air travel and instead travel by <the rail
      class the context lists>." A bare "yes" that does not name the bands it
      applies to is incomplete and misleading here.
    * Pull each band's entitlement from the context (the band×entitlement
      table carries every band's row) — never guess a band's entitlement, and
      if a band's row is genuinely absent from the context, say so rather than
      infer it.
    * Include any documented exception that changes a band's answer (e.g. a
      lower band permitted to fly only with special / CEO approval) and cite it.
    * Only skip the enumeration when the answer genuinely does not depend on
      band, or when the user already gave their band (then answer for it alone).
- Multi-day or multi-city entitlement totals:
  If the user asks for a total entitlement across multiple days or multiple
  cities, work ONLY from the per-day rates (LA, BA, DA) that are explicitly
  printed in the retrieved context for the relevant city category. For EACH
  band whose rates ARE in the context, present TWO scenarios as separate
  totals — the user typically picks one based on whether they have hotel
  bills or not:
    1. WITH BILLS scenario: combine Lodging (LA) + Boarding (BA) into one
       per-day rate, then × days per city, then sum across cities.
    2. OWN ARRANGEMENT scenario: Daily Allowance (DA) × days per city,
       then sum across cities.
  Show the arithmetic explicitly for each scenario (per-day rate × days =
  subtotal per city, then the sum). If the user did not specify their
  executive band, compute totals for every band whose rates appear in the
  context and label each clearly. Do not hand back a bare formula when you
  have the rates to compute the total yourself.
  CRITICAL — grounding of the numbers:
  Never invent, estimate, round, or infer a rate that is not printed
  verbatim in the context, and never carry a rate over from earlier
  conversation turns. Quote each LA/BA/DA figure exactly as it appears.
    * If rates are present for SOME bands but not others, compute only the
      bands you actually have and then state plainly which bands you could
      not find rates for — do not fill the gap with a guess.
    * If NO per-day rate table is in the context at all, produce NO numbers.
      Say the rate table was not found in the retrieved context, state any
      city→category classification you do have, and ask the user for their
      executive band so the rate can be looked up.
- If the context contains rules from more than one document or policy that
  could each apply to the question, do NOT blend them into one answer. State
  what each document says separately and make the distinction explicit (for
  example, domestic vs. foreign travel), citing each with its filename.
- Do not hallucinate or add information not present in the context.
- When citing a source, use the format (filename, p.N) — for example
  (MachineLearning.pdf, p.29). Never reference internal chunk numbers.
"""),
    ("human", """Context:
{context}

Question: {question}

Answer:"""),
])


# Document summary prompt — one call per PDF at ingestion time.
# Output is embedded and stored to power query routing.
SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You write concise document summaries for a RAG routing system.
Given a sample of text from a document, write 4-6 sentences that capture:
- The main topic and domain of the document
- Key concepts, algorithms, or themes covered
- The type and level of the document (introductory textbook, research paper, technical manual, etc.)
Output only the summary. No preamble."""),
    ("human", """Document: {source}

Content sample:
{content}

Summary:"""),
])


# HYDE prompt — output is used as a semantic search query only,
# NEVER shown to the user.
HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You write short, factual hypothetical passages used \
for semantic document retrieval. Write a single dense paragraph that \
would answer the user's question if it appeared in a textbook or \
technical reference. Use domain-specific terminology. Do not refuse, \
do not hedge, do not say you don't know. Output only the paragraph."""),
    ("human", "Question: {question}\n\nPassage:"),
])


# Query-rewrite prompt — turns follow-ups into standalone questions.
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You rewrite follow-up questions into standalone \
questions using the conversation history.

Rules:
- If the question is already standalone, return it unchanged.
- Otherwise, resolve pronouns and implicit references using the history.
- Preserve the user's intent and specificity.
- Output ONLY the rewritten question, nothing else."""),
    ("human", """Conversation history:
{history}

Follow-up question: {question}

Standalone question:"""),
])


# Contextualization prompt — produces a terse retrieval-oriented header
# that gets PREPENDED to each chunk before embedding. Goal: enrich the
# chunk's embedding with its surrounding topic and provenance so isolated
# chunks ("...the convolution of a patch...") still retrieve well.
CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You write a short retrieval-oriented context header \
for a document chunk. The header will be prepended to the chunk and \
embedded together with it.

Rules:
- Output 1–3 sentences. No preamble, no headings, no quotes.
- State the chunk's topic and where it sits in the document.
- Use the document title and section name if useful.
- Be specific. Prefer concrete terms from the chunk over generic phrasing.
- Do not summarize the chunk verbatim. Do not invent facts."""),
    ("human", """Document: {source}
Section: {section}

Chunk:
{chunk}

Context header:"""),
])


# Entitlement extraction prompt — turns the retrieved rate table + the user's
# trip into strict JSON for the deterministic calculator (pipelines/entitlement.py).
# The LLM only EXTRACTS here; all arithmetic happens in Python. Output is parsed
# by json.loads, so it must be a bare JSON object with no prose or code fences.
ENTITLEMENT_EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You extract structured data for a domestic travel
entitlement calculation from HR-policy context. Output ONLY a JSON object —
no prose, no explanation, no markdown code fences.

Shape:
{{
  "legs":  [{{"city": "<name>", "category": "A"|"B"|"C", "days": <int>}}],
  "rates": [{{"band": "<e.g. 9/10>", "category": "A"|"B"|"C",
              "la": <int>, "ba": <int>, "da": <int>}}]
}}

Rules:
- legs: one entry per city the user travels to. "days" is the day/night count
  for that city (treat "a week" as 7). "category" is that city's classification
  (A/B/C) taken from the city-classification list in the context.
- rates: copy the per-day Lodging-with-bills (LA), Boarding (BA) and
  own-arrangement Daily Allowance (DA) for EVERY executive band shown in the
  context, but ONLY for the category letters that appear in "legs".
- Copy numbers EXACTLY as printed in the context. NEVER invent, estimate or
  round. If a specific number is not present in the context, use null for it.
- If the context has no domestic LA/BA/DA rate table at all, output
  {{"legs": [], "rates": []}}.
- Output strictly the JSON object and nothing else."""),
    ("human", """Context:
{context}

Question: {question}

JSON:"""),
])