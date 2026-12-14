# Multi-turn load tests

Start LLMSim with the [sample profile](../examples/load-test-profile.toml).

```sh
RUST_LOG=warn llmsim serve --config examples/load-test-profile.toml
```

## Inline turn shapes

By default, put a marker anywhere in the text of the first user message, such as
`Find the record [[llmsim:s=t2,t1,o300 seed=42]] and summarize it.` The
comma-separated shape has zero or more `tN` steps followed by one `oN` step.
This example requests two parallel calls on the first request, one call on
the second, and a final answer of about 300 tokens. The seed is a signed
64-bit integer. A shape supports up to 128 tool rounds, 128 calls per round,
and 32,768 output tokens. The request's output cap limits the final text.

Send the original user message and the tool-call history on each request.
Responses counts a group of assistant `function_call` items as one round,
Anthropic counts an assistant message containing `tool_use` blocks, and
Chat Completions counts an assistant message with `tool_calls`. Replay the
matching results as `function_call_output`, `tool_result`, or tool-role
messages, respectively. By default, later user messages can add context
without moving a v1 marker. Requests after the last tool round return the
final text again.

For reused threads or seeded history, set `shape_latest_user = true` under
`[response]`. Both v1 and v2 then use the last complete marker in the most
recent marked user message. Tool rounds before that message do not count.
Unclosed excerpts are ignored. A complete but invalid selected marker is an
error. Without this setting v2 already selects the latest v2 marker.

The marker and seed identify a session. A session and step select the same
function names, call IDs, arguments, and final text on each replica. Calls
cycle through a deterministic ordering of the offered functions when the
shape asks for more calls than there are tools. Configure
`[response].shape_tool_allowlist` to limit playback to specific function
names. An empty list permits all offered functions. When no eligible tools
are available, the tool step answers in text using `[response].target_tokens`
and increments `shape_tool_substitutions` in `GET /llmsim/stats`.

Streaming requests with function tools can play inline markers. Set
`[response].shape_main_loop_prompt` to a distinctive fragment of the agent
system instructions to identify main-loop streams, including streams without
tools. Auxiliary requests may carry the same user message and use ordinary
generation. If an auxiliary stream shares the agent system instructions,
set `[response].shape_auxiliary_user_prompt` to distinctive text in its
final user message. Day-profile v2 markers use the latest user message
containing a complete marker. An unclosed marker in a history excerpt is
ignored. A closed marker with invalid syntax or counts is rejected.
Day-profile playback reads Responses `additional_tools` declarations after
toolkit activation. A supplied role must be `developer`. Omitting the role
retains the implicit developer declaration. An invalid role returns HTTP 422
with a JSON `invalid_request_error` and increments `total_errors`.
For permitted deferred targets
(`exec_command` and `url_scraper`), an offered `activate_toolkit` helper can
run without its own allowlist entry. Activation does not advance the scripted
round or its fault key.
`shape_tool_calls_by_name` counts emitted tools on completed inline streams. `GET /llmsim/stats` reports `main_loop_requests` and
`auxiliary_requests` for generation requests classified by this rule.
`auxiliary_requests_by_model_and_purpose` breaks down the same auxiliary
total. Responses requests with the Model ML router, commentator, result
summary and title schemas use their call names. A configured auxiliary
control-message match uses `side_call`. Other requests use `other`, and
models beyond the counter's name and cardinality limits use `_other`.
The counters retain no prompts. Embeddings have their own request counter.
`shape_requests` counts the main-loop requests that resolved an inline step.
The server releases active generation requests when the client disconnects.

Inline playback takes precedence over named scenarios and scripts. Use [named scenarios](scenarios.md) for per-step stalls,
stream cuts, and scripted failures. With the Responses API, send the full
history with `store: false` for round-robin tests. Continuation by
`previous_response_id` requires the replica that stored the parent.

## Model profiles and usage

Add a `[model_profiles."<glob>"]` table with `ttft_ms`, `tokens_per_second`,
and `output_tokens`. TTFT and output length accept a fixed integer, an
inclusive range such as `[650, 1100]`, or a log-normal distribution specified
as `{ median = 850, p99 = 2200 }`. The `*` wildcard matches any number of
characters and `?` matches one. Exact names win, then the most literal
characters, fewest wildcards, and alphabetically first glob. Models without a
match use the existing `[latency]` settings or built-in model timings and
`[response].target_tokens`. Profile TTFT includes the simulated startup wait. To override the entire
delay of a non-streaming Responses call with a specific JSON schema name,
add a `[response_schema_duration_ms."<model>"]` table. For example,
`Summary = { duration_ms = { median = 800, p99 = 1500 }, max_ms = 1800 }`
applies only when the requested JSON schema is named `Summary`.
Set `[latency].prefill_us_per_token` to add prompt-size-dependent prefill.

The output-length distribution applies to the ordinary length-based
generators. OpenAI reasoning uses part of the profiled output budget.
Responses preserves schema-generated JSON and uses the remaining budget for
reasoning when enabled. Inline shapes, named scenarios, scripts, fixed or
echo text, and forced tool calls set their own response length. Named
scenarios can also override pacing.

For each observed model with a profile, `GET /llmsim/stats` reports
`configured_tokens_per_second`, `achieved_tokens_per_second`,
`completed_streams`, `generation_seconds` and `output_tokens` in `model_output_rates`. The
achieved rate is the sum of measured output tokens divided by the sum of
their generation durations. It measures server-paced output after TTFT and
excludes hidden reasoning, interrupted streams, and scenario steps with
their own rate, speed multiplier, or stall. An achieved rate is `null`
until a sample completes. LLMSim counts a stream when the server emits its terminal
event. An earlier disconnect releases the active request and contributes
neither completed output nor a rate sample.

To check one run, take snapshots before traffic and after drain. Require
matching `instance_id` values and a positive increase in completed streams.
For each sampled model divide the increase in `output_tokens` by the increase
in `generation_seconds`. The latter sums durations across concurrent streams.
For a 5% tolerance compare `abs(interval_rate / configured - 1)` with `0.05`.

Set the top-level `token_estimate = "bytes"` to estimate prompt text at one
token per four UTF-8 bytes. Request framing and supported input-image
estimates still apply. The default is `"tiktoken"`. The estimate is used for
input validation, usage, prompt caching, and prefill on the three generation
endpoints, and for Anthropic's count-tokens endpoint. Output usage is counted
separately. OpenAI reports cached reads in input token details and estimates
writes for GPT-5.6 and later at the simulator's existing implicit prefix
boundaries. Responses checks the context limit using the same prompt estimate
as usage, including tool definitions, replayed web searches and function
outputs. Offered tool definitions form the first cache boundaries. Changing
a definition invalidates the cached conversation after it. Ordinary Responses
and Chat Completions include hidden reasoning in billed output, and apply
post-TTFT pacing to visible tokens in both streaming and non-streaming modes.
Inline shapes give a single output budget and simulate no hidden reasoning. Anthropic
reports cache reads and writes separately from uncached input tokens.

## Seeded faults and logging

Set `[errors].seed` to reproduce configured fault draws across replicas.
The draw uses the run seed, the same session and step as inline playback, and zero-based
`x-stainless-retry-count` header. A missing or invalid header means attempt
zero. Unmarked requests use a hash of the first user text for their session.
Named scenarios use their existing step identity and the same retry header
for `fail_first`, `error_rate`, and stream cuts. With a run seed, configured
overload bursts on these endpoints become independent per-attempt overloads
with the configured retry delay. Explicit per-key quotas and prompt caches
retain their own server-local state.

Without an error seed, configured random faults and named scenario attempt
tracking use their existing behavior. Inline shapes always use the retry
header for their attempt number. Set `RUST_LOG=warn` or `RUST_LOG=off` to
silence request logs in server mode. With no `RUST_LOG`, the default logging
levels apply.
