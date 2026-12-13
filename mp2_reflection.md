# MP2 — Supply Chain Policy Assistant

## 1. What worked
I used five supply chain policy documents covering FC fulfillment, last-mile delivery, inventory, returns and cross-border logistics.
I used the recursive chunking approach from Week 8, along with section headings. The five documents produced 35 chunks. I used the MD5-based integer IDs from our practice sessions instead of UUIDs, as I was more familiar with the MD5 approach. Batch-based embedding of chunks was also new to me.
The final CLI validation achieved 5/5 source matches and 18/18 literal fact matches, with an average end-to-end latency of 2,643 ms.

## 2. What did not work
The hardest question was Q5 on cross-border logistics because it required transport targets, customs clearance targets and broker escalation requirements from three different sections.
I first tested the code in a notebook, and the first two validation runs matched only 3/5 and 4/5 of its expected facts.
I also encountered a JSONDecodeError when moving from the notebook to the CLI because the learner JSONL file had a blank first line. Removing the blank line resolved the issue.

## 3. What I would change
I added "breach" as an expected fact, but the generated answer stated that customs clearance was beyond the 48-hour target instead of using the word "breach". Although the meaning was correct, the validation did not match this fact. I would consider using the LLM-as-judge rubric from Week 6 alongside literal fact matching.
Since my point IDs are generated based on document content, modifying a document, such as changing an SLA from 48 to 72 hours, would generate a different point ID. Both the old and new chunks could remain in Qdrant, potentially resulting in conflicting answers. I would need to remove outdated points from my Qdrant collection whenever documents are updated.

## 4. One surprise
During a separate Q5 diagnostic run in the notebook, all three required sections were retrieved, and the answer correctly stated that customs clearance was beyond the 48-hour target. However, it scored 4/5 because the answer did not contain the exact word "breach".
Across the three completed validation runs, the overall literal fact-match scores were 16/18, 17/18 and 18/18 with the same core RAG settings.
This showed me that LLMs do not necessarily behave like traditional deterministic software. Even with the same inputs and settings, the generated responses can vary. Without inspecting the actual answers from each run, we cannot determine whether the lower scores were caused by incorrect answers, missing information or simply differences in wording.