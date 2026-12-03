# Sample mock interview

A small script to try the tool. Each numbered heading is a question; lines
starting with `>` under it are the prepared answer, copied into the transcript
so you can compare it with what you actually said.

## Warm-up

### 1. Tell me a little about yourself and what you're working on now.

> Two or three sentences: current role, the kind of systems I build, and why
> this position is the natural next step.

### 2. Why are you interested in this role?

## Technical round

### 3. How would you make a webhook handler safe to retry?

> Store the provider's event id with a unique constraint, make the handler
> idempotent, acknowledge fast and do the work in a queue.

### 4. Walk me through how you'd debug a slow PostgreSQL query in production.

### 5. When would you choose WebSockets over server-sent events?

## Behavioral

### 6. Tell me about a time you disagreed with a technical decision. What did you do?

### 7. Describe a project that didn't go to plan. What did you learn?

## Closing

### 8. What questions do you have for us?
