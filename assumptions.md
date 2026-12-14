# Part A: Questions and assumptions

I've ordered these by how much the answer would change the design. Every question comes with the assumption I'll build on if the answer is "it depends" or if I hear nothing back. I'm not asking about cloud, models or frameworks. Those are my calls, and the design document gives the reasons.

---

### 1. What situation, and which area's rules apply? (Executive Director)
What do people come to Meridian about (housing, immigration, benefits, debt, something else)? Do the rules differ by region? Are there hard deadlines, such as "you have 14 days to respond"?

**Why it matters:** "Time-sensitive and rules-heavy" means a wrong date or a wrong region does real harm. This answer decides how much the assistant may say on its own.

**Assumption:** One country. Some rules vary by region, and the documents say so only some of the time. Deadlines exist, and they are the most dangerous content we have. The assistant will **never work out a deadline for a specific person**. It quotes the rule, cites the document, shows the date the document was last reviewed, and tells the person to confirm with Meridian. Where a region matters and the person hasn't said theirs, it asks before answering.

### 2. Where exactly is the line between information and advice? (Legal counsel)
Would you accept "Meridian's guidance says this applies to situations like the one you describe [source]"? Is it the move to "you qualify" or "you should do X" that you can't accept? Will you approve the wording of disclaimers and refusals?

**Why it matters:** This one line decides whether the product is useful or useless. I'd rather draw it in code than in a disclaimer.

**Assumption:** Information means summarising or quoting Meridian's material, with a citation and the conditions under which it applies. Advice means applying a rule to the person and reaching a conclusion ("you're eligible", "you'll win"), or choosing between their options for them. The system does the first and refuses the second, and refusing means pointing to a human. Legal approves a fixed set of refusal and disclaimer texts and a set of tricky test questions before launch. These are a launch gate, not a nice to have.

### 3. Do people ever reach you in danger? (Executive Director, Head of Operations)
Does anyone call in immediate danger: self-harm, violence, losing their home tonight, detention? What do staff do today when that happens?

**Why it matters:** An LLM must not improvise a response to someone in crisis.

**Assumption:** Yes, it happens. A crisis check runs **before** search or generation, in both languages, and is tuned so it doesn't miss real cases even at the cost of some false alarms. When it fires, the person gets a fixed, human-written message with emergency and helpline contacts. The model generates nothing. Staff own that message.

### 4. What does the phone team actually spend its time on, and how should hand-offs reach them? (Head of Operations)
Calls per day, the most common reasons people call, opening hours. Would you prefer a callback request, a booked slot, or "call us at these times"?

**Why it matters:** Getting the escalation path wrong is how we would create more work than we remove.

**Assumption:** The assistant passes a case on as a **short structured summary that the person has approved**: their topic, their region, what the assistant already showed them, and a contact method. It does not pass on the raw chat. Hand-offs go into a queue with a **daily cap that Ops sets**. Once the queue is full, the assistant stops promising callbacks and shows phone hours instead. We report Ops impact as calls avoided minus hand-offs created, not as chats served.

### 5. Which documents count as the truth? (Head of Operations / content owners)
Who owns each document? When was each one last checked? When a third-party document disagrees with Meridian's own, which one wins? Is there an edit history?

**Why it matters:** With 1,500 documents of uneven quality, updated weekly by non-technical staff, retrieval will confidently show the wrong document unless we know which ones can be trusted.

**Assumption:** Meridian's own documents beat third-party ones. Every document needs a small metadata record: owner, language, region, and a review-by date. Staff add it through a simple form or sheet. **A document without that record, or past its review date, can be shown as further reading but cannot be used to support an answer.** When two documents still in force disagree, the assistant shows both and sends the question to a human instead of picking one.

### 6. Which two languages, and is the material in both? (Executive Director / Partner)
Which languages? Does every document exist in both, or mostly in one? Do people mix the two in one message?

**Why it matters:** If one language gets worse service, quality for the people who speak it will silently be worse.

**Assumption:** Most documents are in language A, and only some are in language B. The assistant answers in the person's language from sources in either one. When the source is in the other language, it says so and links the original. Each language has its own test set and its own launch gate, so if language B falls short, it launches with retrieval only ("here are the relevant guides") rather than generated answers. Adding a third language should mean adding a test set, not re-architecting.

### 7. What will the national launch look like? (Partner organisation)
TV, radio, social or SMS? What time of day? Can we soft-launch in one region first? Will the promotion also show the phone number?

**Why it matters:** An unknown audience size plus a hard budget cap means the first day is the most likely day to fail, and failing in public is the expensive kind.

**Assumption:** Plan for 50–100× normal traffic in the first 48 hours. The service drops through fixed tiers as load or spend rises: full answers first, then cited excerpts with no generation, then a static page of top guides with phone hours. It never just goes down. A soft launch with one partner region starts at least two weeks before the national date.

### 8. What does the USD 2,500 cover? (Finance)
Hosting, model inference, monitoring, translation, SMS? Is it a monthly cap where one big day can borrow from the rest of the month, or a cap per day?

**Why it matters:** A spike that spends the whole month's budget in one afternoon isn't solved by "we'll revisit if it works."

**Assumption:** It covers every infrastructure and third-party cost, but not staff time. The cap is enforced in code, not by watching a dashboard. Each day gets a budget of 1/30 of the month, and a spike day may spend up to 3× that. Past that point the service drops a tier (see Q7). It never spends past the monthly ceiling.

### 9. What counts as "impact", and how much may we keep to prove it? (Funder liaison, Legal counsel)
Is the number of people helped enough, or does the funder want outcomes? Under what consent can we store conversations?

**Why it matters:** Impact numbers push us to store more data. We have no security team, which pushes us to store less.

**Assumption:** Impact is reported from **aggregate counts**: sessions, topics, answered versus declined versus handed off, quick "did this help?" feedback, and hand-offs. We keep no identifiers. Conversation text is redacted of personal details before storage, kept for 30 days for quality review, and then deleted. We follow up on outcomes only if the person clearly says yes, and this is out of scope for the first quarter. If the funder needs more, that becomes a consent decision for Legal, not a logging change.

### 10. Where do people actually reach you? (Executive Director)
Do people find Meridian through a website, WhatsApp, SMS, or referrals? Is a mobile web page acceptable at launch?

**Why it matters:** "Low-end phones on poor connections" can mean a light web page or a messaging app. The two have very different costs and constraints.

**Assumption:** At launch it's a lightweight mobile web page. No login, no app install, a small first load (under 100 KB), the conversation kept only in the session, and it works over a slow connection. WhatsApp comes after launch, once costs and template rules are understood.

---

*If nothing else comes back, I will design on exactly these assumptions and mark each one in the design doc where it affects a decision.*
