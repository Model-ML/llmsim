---
type: Specification
title: Stateless Turn Shapes and Load Profiles
description: Replay portable agent turns and measure output pacing against configurable model profiles.
tags:
  - llmsim
  - simulation
  - load-testing
---
# Stateless Turn Shapes and Load Profiles

## Abstract

Load tests need agent conversations that behave consistently when requests
land on independent replicas. Inline turn shapes derive work from the
submitted history. Model profiles control timing and default length, and
attempt-keyed faults let a retry move between replicas.

## Requirements

**R1**. HTTP Responses, Anthropic Messages, and Chat Completions recognize
`[[llmsim:s=<shape> seed=<signed-i64>]]` in the first user message. The shape
grammar is `(tN,)*oN`, where each positive `tN` is a tool-call round and the
positive `oN` is the final output length. Count replayed assistant rounds
with tool calls, including parallel calls as one round. Keep this resolution
independent of request order and server state. Play inline steps on streaming
main-loop requests. Classify those streams by offered functions or, when
configured, by a fragment of the system instructions. Count main-loop and
auxiliary generation requests separately. Allow an explicit auxiliary
control-message match for side calls sharing the same system instructions.
Break down auxiliary request counts by model and recognized purpose using
bounded labels without retaining prompt content.
For day-profile v2 markers, choose the latest user message with a complete
marker, ignoring unclosed marker fragments in history excerpts. Support
opting in to that rule for v1 to replay a new turn in a seeded thread.
Reject a selected marker with invalid syntax or counts.

**R2**. Hash the marker payload and seed into the session identity. Pick and
reuse only offered functions permitted by the optional allowlist. Produce
arguments using the shared JSON Schema generator, and record a text
substitution when no eligible tool is offered. Render normal terminal usage
in the provider's wire format. In Responses, include functions declared
by developer `additional_tools` history in the available tool set. Reject
an explicit non-developer role with a structured Responses error. Permit the offered activation helper for an
allowed deferred target, including when the allowlist is empty.

**R3**. Resolve optional glob-based model profiles for TTFT, output rate,
and default output length. Fall back to existing defaults when no glob
matches. Report the achieved rate for completed, profile-paced streams so
load tests can detect drift against the configured rate. Scheduled output
uses one clock per stream to avoid accumulating timer rounding at each delta.
Allow an optional total delay profile for non-streaming Responses requests
matched by exact model and JSON schema name. Expose a simulator instance ID
and cumulative pacing time, token count and stream count per model so a
consumer can measure a single interval and detect restarts.

**R4**. A configured run seed makes random faults and named scenario retries
reproducible for explicit history. Read the SDK's zero-based retry header
on each request. Anchor faults to the same marked turn and scripted round
as playback. Keep existing unseeded fault behavior. Stored-response
continuation retains its server-local history dependency.

**R5**. Provide an opt-in byte estimate for input accounting and keep the
tokenizer as the default. Usage includes available cache read and write
fields and accounts for the completed output. Track active HTTP generation
through the handler and body lifetime so a disconnect releases the request.
Credit completed output and rate samples only when emitting the terminal
event. Use the same Responses prompt count for validation and usage,
including replayed searches and tool results. Key cache prefixes on offered
tool schemas before the conversation. Exclude
hidden reasoning from post-TTFT pacing in ordinary OpenAI text generation.

See the [operator guide](../../docs/load-test-profiles.md) for configuration,
marker limits, and the metrics contract.
