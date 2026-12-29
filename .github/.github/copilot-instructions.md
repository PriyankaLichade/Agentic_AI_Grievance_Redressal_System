This is a government grievance system meant for real deployment, not a demo.
- Security and privacy first; validate input and check roles in the backend.
- No secrets or default passwords in code or examples.
- Never log or send personal data to third parties.
- AI never rejects a case or closes a sensitive one.
- LLM, database, messaging and storage must be swappable by config.
- PostgreSQL with migrations is the target.
- UI must meet WCAG 2.1 AA.
- Every change needs tests. Never claim something works without running it.