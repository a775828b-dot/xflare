#!/usr/bin/env python3
"""
collect_glm_profile.py

Drive an OpenAI-compatible chat-completions server with 12 diverse prompts to
collect a representative GLM-5.3 MoE expert-routing profile for
--weighted-knapsack.

Only Python standard-library modules are used:
    urllib.request, json, time, argparse, sys

Example:
    python collect_glm_profile.py \
        --url http://127.0.0.1:30000/v1/chat/completions \
        --model glm-5.3 \
        --max-tokens 220 \
        --timeout 180
"""

import argparse
import json
import sys
import time
import urllib.request


def build_long_context_prompt():
    """
    Deterministically synthesize a medium-long context of roughly 3500 tokens.
    The text is intentionally paragraph-based and ends with a concrete question.
    """
    domains = [
        "distributed storage",
        "GPU inference scheduling",
        "network congestion control",
        "database query planning",
        "operating-system memory management",
        "compiler optimization pipelines",
        "fault-tolerant consensus",
        "vector search indexing",
        "stream processing backpressure",
        "secure multi-party computation",
        "observability and tracing",
        "container runtime isolation",
        "remote procedure call middleware",
        "time-series compression",
        "recommendation feature stores",
        "batch and stream unification",
        "hardware-aware model serving",
        "distributed transaction isolation",
        "service mesh traffic policy",
        "large-scale log replication",
        "cache coherence and invalidation",
        "workflow orchestration semantics",
        "resource-aware cluster scheduling",
        "privacy-preserving analytics",
        "model quantization pipelines",
        "multi-tenant rate limiting",
        "federated query execution",
        "incremental materialized views",
        "low-latency storage engines",
        "fault injection and chaos testing",
        "distributed tracing sampling",
        "schema evolution governance",
        "GPU memory fragmentation control",
        "adaptive batching strategies",
        "network telemetry aggregation",
        "consistency under partial failure",
        "data locality and placement",
        "checkpoint and recovery design",
        "request prioritization policies",
        "capacity planning under bursts",
        "semantic caching for inference",
        "speculative execution trade-offs",
        "tail-latency diagnosis",
        "multi-region replication",
        "stateful autoscaling",
        "privacy budgets in telemetry",
        "query federation pushdown",
        "resource isolation for accelerators",
        "backfill and replay correctness",
        "end-to-end performance attribution",
    ]

    aspects = [
        "the dominant cost is often not the nominal algorithm but the interaction between queueing, data movement, and scheduling granularity",
        "a useful design review separates steady-state throughput from burst behavior and from recovery behavior after partial failure",
        "the most dangerous assumptions are usually hidden in default timeouts, retry policies, and implicit ordering guarantees",
        "measurement should distinguish CPU time, GPU time, memory bandwidth, network round trips, and waiting time",
        "small changes in batching policy can shift pressure from compute to memory and then to the network in non-obvious ways",
        "the correctness argument should state invariants explicitly and identify which component is allowed to violate them temporarily",
        "capacity planning must account for skew, hot keys, and the difference between average and tail resource consumption",
        "observability is most valuable when it can attribute latency to a specific stage rather than only report an aggregate",
        "a robust system usually has a clear degradation mode that is cheaper than failure and easier to reason about than silent corruption",
        "the trade-off between freshness and efficiency should be made explicit rather than buried in cache expiration defaults",
        "the safest rollout strategy is often to isolate one dimension of change, measure it, and only then combine it with other changes",
        "the operational burden of a mechanism is part of its design cost, not an afterthought",
        "resource limits should be expressed in units that match the bottleneck being controlled",
        "the interaction between admission control and retries is a common source of self-inflicted overload",
        "a good benchmark includes adversarial cases, not only the happy path with warm caches and uniform requests",
        "the system should expose enough internal state to explain why a request was delayed, dropped, or rerouted",
        "the difference between logical correctness and performance isolation matters when multiple tenants share hardware",
        "a design that is simple under normal operation can become fragile if recovery requires global coordination",
        "the most effective optimizations often remove unnecessary work rather than accelerate necessary work",
        "the boundary between control plane and data plane should be chosen to minimize coupling during failure",
        "the choice of consistency model should be tied to user-visible semantics, not only to implementation convenience",
        "the cost model for a distributed system must include coordination overhead and the probability of conflict",
        "the behavior under clock skew and message reordering should be analyzed explicitly",
        "the system should distinguish transient overload from persistent capacity shortage",
        "the most useful dashboards show rates, saturation, errors, and latency distributions together",
        "the design should avoid hidden unbounded queues and instead make backpressure visible",
        "the interaction between compression, encryption, and batching can dominate end-to-end latency",
        "the placement of state determines both failure domains and the cost of scaling",
        "the system should have a clear story for draining, migrating, and rebuilding state",
        "the difference between idempotency and exactly-once delivery should be stated precisely",
        "the most reliable way to handle partial failure is often to make operations retry-safe and observable",
        "the choice of sharding key can create hot spots that are invisible in small tests",
        "the system should bound the amount of work performed per request and per time window",
        "the interaction between caching and consistency is usually more subtle than the cache implementation itself",
        "the design should identify which metadata is authoritative and which is derived",
        "the cost of a retry is not only the retry itself but also the extra load it creates during failure",
        "the system should distinguish user-visible latency from internal queueing latency",
        "the most important safety property is often the one that prevents a bad state from becoming permanent",
        "the design should include a way to detect and repair divergence rather than assuming it cannot happen",
        "the performance model should be validated with controlled experiments and not only with intuition",
        "the system should make it easy to compare configurations under identical workload conditions",
        "the interaction between garbage collection and latency is especially important for managed runtimes",
        "the design should avoid relying on synchronized clocks for correctness when logical ordering is sufficient",
        "the most useful failure tests are those that interrupt the system at the least convenient moment",
        "the system should expose a stable notion of progress even when individual components are degraded",
        "the difference between isolation and fairness matters when resources are shared across tenants",
        "the design should state what happens when the control plane is unavailable",
        "the system should avoid coupling recovery time to the total amount of historical data",
        "the most effective way to reduce tail latency is often to reduce variance rather than improve the mean",
        "the design should make the common case fast without making the uncommon case unsafe",
    ]

    paragraphs = []
    for i, domain in enumerate(domains, start=1):
        aspect = aspects[(i - 1) % len(aspects)]
        paragraph = (
            "Section {i:02d} — {domain}. This note examines {domain} in the context "
            "of a production inference and data-serving platform. The central observation "
            "is that {aspect}. A practical review should therefore connect the local "
            "mechanism to the end-to-end request path, including admission control, "
            "queueing, scheduling, data movement, retries, and observability. In this "
            "section, the discussion is deliberately scoped to one dimension of the "
            "problem: how the mechanism behaves under normal load, how it degrades "
            "under burst load, and how it recovers after a partial failure. The goal is "
            "not to prescribe a single implementation, but to make the trade-offs "
            "explicit enough that an engineer can choose a design consistent with the "
            "service-level objectives. For {domain}, the most useful measurements are "
            "usually latency distributions, queue depth, resource saturation, error "
            "rates, and the rate of state transitions. These measurements should be "
            "interpreted together because an improvement in one dimension can shift "
            "pressure into another. The section also emphasizes that configuration "
            "defaults are part of the design: timeouts, retry budgets, batch sizes, "
            "cache expiration, and concurrency limits can dominate behavior if they "
            "are chosen without a model of the workload. Finally, the section notes "
            "that a robust design should have a clear degradation mode, a bounded "
            "amount of work per request, and a way to attribute latency to a specific "
            "stage. These properties make the system easier to operate and easier to "
            "compare across configurations."
        ).format(i=i, domain=domain, aspect=aspect)
        paragraphs.append(paragraph)

    context = "\n\n".join(paragraphs)
    question = (
        "\n\nConcrete question: Using only the principles and trade-offs described "
        "above, propose a concise design review checklist for a multi-tenant LLM "
        "inference service that must control tail latency during bursty traffic. "
        "Your checklist should cover admission control, batching, KV-cache memory "
        "pressure, retry behavior, observability, and graceful degradation. For each "
        "item, state the invariant or metric that makes the item actionable. Keep the "
        "answer structured and avoid introducing assumptions that are not supported "
        "by the context."
    )
    return context + question


def build_prompts():
    """
    Return a list of 12 prompt dictionaries. Each dictionary contains:
        name: short human-readable label
        messages: OpenAI-compatible chat messages
    Temperature is assigned by 1-based prompt index in main().
    """
    prompts = []

    # 1. Python algorithms & data structures
    prompts.append({
        "name": "python_lru_cache_async_rate_limiter",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Implement, in clean Python 3, two components and explain their "
                    "complexity and concurrency assumptions:\n"
                    "1. A thread-safe LRU cache with O(1) get and put, using "
                    "collections.OrderedDict or an explicit doubly linked list plus "
                    "dict. Include capacity validation, eviction, and a small test.\n"
                    "2. An asyncio token-bucket rate limiter that supports burst "
                    "capacity, refill rate, and fair waiting without busy polling. "
                    "Show how to use it around an async HTTP call.\n"
                    "Discuss race conditions, cancellation, clock choice, and how the "
                    "LRU cache would need to change if used from async code. Provide "
                    "runnable code and a few focused unit tests."
                ),
            }
        ],
    })

    # 2. Rust systems programming
    prompts.append({
        "name": "rust_lockfree_ring_buffer_unsafe",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Design and implement a single-producer single-consumer lock-free "
                    "ring buffer in Rust using MaybeUninit, UnsafeCell, and atomics. "
                    "The buffer should support push and pop without allocation on the "
                    "hot path and should be usable for passing fixed-size messages "
                    "between threads. Explain the memory ordering choices for head and "
                    "tail, the safety invariants, and why the unsafe code is sound. "
                    "Include a small example with two threads and discuss what changes "
                    "for a multi-producer multi-consumer design. Also mention common "
                    "pitfalls such as false sharing, dropped values, and using Relaxed "
                    "where Acquire/Release is required."
                ),
            }
        ],
    })

    # 3. CUDA / Triton kernel optimization
    prompts.append({
        "name": "cuda_triton_kernel_optimization",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain how to optimize a fused softmax-plus-matmul CUDA/Triton "
                    "kernel for a transformer attention block. Cover tiling, shared "
                    "memory usage, register pressure, vectorized loads, masking, "
                    "num_warps/num_stages, and the trade-off between recomputation and "
                    "memory traffic. Then provide a Triton kernel sketch for a fused "
                    "row-wise softmax followed by a small matrix multiply, including "
                    "the launch configuration. Discuss how you would benchmark it "
                    "against a PyTorch reference and what metrics (occupancy, achieved "
                    "bandwidth, tensor-core utilization, tail latency) you would use to "
                    "decide whether the kernel is actually better."
                ),
            }
        ],
    })

    # 4. Chinese technical deep-dive
    prompts.append({
        "name": "zh_raft_vs_paxos_deep_dive",
        "messages": [
            {
                "role": "user",
                "content": (
                    "请用中文做一次技术深度分析：比较分布式共识算法 Raft 与 Paxos。"
                    "要求覆盖：角色与状态机、领导者选举、日志复制、提交规则、安全性"
                    "与活性、成员变更、快照与日志压缩、网络分区下的行为、客户端请求"
                    "处理，以及工程实现复杂度。请说明两者在“可理解性”和“可实现性”"
                    "上的差异，并给出在分布式数据库、配置中心、元数据服务等场景中的"
                    "选型建议。最后用一个表格总结关键差异，并指出哪些常见误解需要"
                    "避免。"
                ),
            }
        ],
    })

    # 5. Chinese long-form analysis & summarization
    prompts.append({
        "name": "zh_kv_cache_quantization_sparse_attention",
        "messages": [
            {
                "role": "user",
                "content": (
                    "请用中文写一篇长文分析并做结构化总结：主题是“AI 推理系统中的 "
                    "KV Cache 量化与稀疏注意力”。请讨论：KV Cache 的显存占用模型、"
                    "量化粒度（per-tensor/per-channel/per-token/per-head）、INT8/FP8/"
                    "INT4 的误差来源、校准与离群值处理、与 PagedAttention 和连续批处理"
                    "的结合、稀疏注意力的模式（局部窗口、块稀疏、检索式、动态稀疏）、"
                    "精度与吞吐/延迟的权衡、长上下文场景下的收益与风险、评测指标和"
                    "线上灰度策略。请给出一个面向生产部署的分析框架，并在最后用 8 条"
                    "要点总结。"
                ),
            }
        ],
    })

    # 6. Math / Olympiad proof
    prompts.append({
        "name": "math_olympiad_number_theory_combinatorics",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve the following Olympiad-style problem with a complete proof.\n\n"
                    "Let p be an odd prime. Consider all subsets S of {1, 2, ..., p}. "
                    "For each subset S, let sigma(S) be the sum of its elements, with "
                    "sigma(empty) = 0. Prove that the number of subsets S for which "
                    "sigma(S) is divisible by p is exactly\n"
                    "    (2^p + (p - 1) * (-1)^((p-1)/2)) / p\n"
                    "when p is odd. You may use roots of unity or a combinatorial "
                    "argument, but you must justify every step. Then specialize to "
                    "p = 5 and p = 7 and verify the formula numerically. Finally, "
                    "explain which part of the argument uses the fact that p is prime."
                ),
            }
        ],
    })

    # 7. SQL & database query optimization
    prompts.append({
        "name": "sql_database_query_optimization",
        "messages": [
            {
                "role": "user",
                "content": (
                    "You are given a PostgreSQL-like schema:\n"
                    "  users(id, tenant_id, email, created_at)\n"
                    "  orders(id, user_id, tenant_id, status, total_cents, created_at)\n"
                    "  order_items(id, order_id, sku, quantity, unit_price_cents)\n"
                    "  events(id, tenant_id, user_id, event_type, payload jsonb, created_at)\n"
                    "A query filters orders by tenant_id and created_at, joins users, "
                    "aggregates order_items, and uses a correlated EXISTS on events. "
                    "Explain how to diagnose and optimize it. Cover EXPLAIN/EXPLAIN "
                    "ANALYZE, selectivity estimation, composite and partial indexes, "
                    "join order, aggregation strategy, partition pruning, avoiding "
                    "N+1 patterns, and JSONB indexing. Then rewrite the query in a more "
                    "efficient form and explain which indexes you would add. Include "
                    "caveats about write amplification and index maintenance."
                ),
            }
        ],
    })

    # 8. Linux kernel / networking troubleshooting
    prompts.append({
        "name": "linux_kernel_networking_troubleshooting",
        "messages": [
            {
                "role": "user",
                "content": (
                    "A Linux service on a Kubernetes node shows intermittent 2-5 second "
                    "latency spikes and occasional TCP retransmits under load. The pod "
                    "uses host-network=false, the node has multiple interfaces, and the "
                    "application uses persistent HTTP/1.1 connections. Walk through a "
                    "systematic troubleshooting plan covering: ss/netstat, ip route, "
                    "conntrack table pressure, qdisc and bufferbloat, NIC ring buffers, "
                    "IRQ affinity, RPS/RFS, TCP retransmit and SACK behavior, DNS, "
                    "kube-proxy/iptables or eBPF dataplane, and kernel logs. Explain "
                    "which commands you would run, what output would indicate each "
                    "hypothesis, and how to distinguish application-level stalls from "
                    "kernel/network-level stalls. Finish with a prioritized checklist."
                ),
            }
        ],
    })

    # 9. Structured JSON extraction & schema transformation
    prompts.append({
        "name": "structured_json_extraction_schema_transform",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Extract structured data from the following messy support ticket "
                    "and transform it into the target schema. Return only valid JSON, "
                    "with no markdown fences and no extra commentary.\n\n"
                    "Ticket text:\n"
                    "\"Hi, I'm Mei from Acme Robotics. Our tenant is acme-prod-17. "
                    "Since 2025-03-04 around 09:15 UTC, the vision-inference endpoint "
                    "v2 has been returning 503s for about 12% of requests. We tried "
                    "restarting pod inference-7f9c twice; it helped for 10 minutes. "
                    "Please escalate to P1. Contact: mei.chen@example.com. Billing ID "
                    "is not relevant. The affected region is eu-west-1 and the model is "
                    "glm-vision-3.\"\n\n"
                    "Target schema:\n"
                    "{\n"
                    "  \"tenant_id\": string,\n"
                    "  \"priority\": one of [\"P0\",\"P1\",\"P2\",\"P3\"],\n"
                    "  \"region\": string,\n"
                    "  \"service\": string,\n"
                    "  \"model\": string,\n"
                    "  \"incident_start_utc\": ISO-8601 string or null,\n"
                    "  \"error_rate_percent\": number or null,\n"
                    "  \"actions_taken\": array of strings,\n"
                    "  \"contact\": {\"name\": string or null, \"email\": string or null},\n"
                    "  \"needs_billing\": boolean\n"
                    "}\n\n"
                    "Also explain, in one short paragraph after the JSON, which fields "
                    "required inference and which were directly extracted. But remember: "
                    "the first part must be only valid JSON."
                ),
            }
        ],
    })

    # 10. Multi-turn debugging dialogue: 2 user turns + 1 assistant turn
    prompts.append({
        "name": "multi_turn_debugging_dialogue",
        "messages": [
            {
                "role": "user",
                "content": (
                    "I have a Python asyncio service that calls an OpenAI-compatible "
                    "endpoint. Under load, some requests hang until the client timeout, "
                    "and then I see 'Task exception was never retrieved'. Here is the "
                    "core loop:\n\n"
                    "async def worker(q):\n"
                    "    while True:\n"
                    "        item = await q.get()\n"
                    "        try:\n"
                    "            async with session.post(url, json=item) as r:\n"
                    "                data = await r.json()\n"
                    "            await q.task_done()\n"
                    "        except Exception:\n"
                    "            pass\n\n"
                    "What are the most likely bugs and how should I fix them?"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "The most likely issues are: (1) swallowing exceptions hides "
                    "cancellation and transport errors; (2) q.task_done() is skipped on "
                    "failure, so q.join() can hang forever; (3) there is no explicit "
                    "timeout around the HTTP request; (4) the session may be shared "
                    "incorrectly across event loops or closed while workers are still "
                    "using it; (5) unbounded queue growth can turn latency into memory "
                    "pressure. A safer pattern is to use a bounded queue, wrap the "
                    "request in asyncio.timeout(), call task_done() in a finally block, "
                    "log exceptions with context, and propagate cancellation. Also "
                    "check connector limits and whether the server is returning 429/503 "
                    "without Retry-After handling."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Thanks. I changed the code to use a bounded queue and a finally "
                    "block, but now I occasionally see 'TimeoutError' from "
                    "asyncio.timeout() and the worker exits. I want the worker to keep "
                    "running, record the failure, and apply exponential backoff with "
                    "jitter without blocking other workers. Show me a corrected worker "
                    "loop and explain how to avoid retry storms. Also tell me what "
                    "metrics I should add to distinguish server-side slowness from "
                    "client-side connection-pool exhaustion."
                ),
            },
        ],
    })

    # 11. English technical writing & API specification
    prompts.append({
        "name": "english_technical_writing_api_spec",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a concise but complete API specification for a service that "
                    "manages asynchronous model-inference jobs. The API should support "
                    "creating a job, retrieving job status, cancelling a job, and "
                    "streaming partial results. Include: resource model, endpoint "
                    "definitions, request/response JSON examples, idempotency semantics, "
                    "authentication assumptions, pagination for listing jobs, error "
                    "codes, rate-limit headers, retry guidance, and lifecycle states. "
                    "Use clear technical English and make the specification suitable for "
                    "an OpenAPI-minded engineering audience. Call out any ambiguity that "
                    "would need a product decision."
                ),
            }
        ],
    })

    # 12. Medium-long context (~3500 tokens synthesized deterministically)
    prompts.append({
        "name": "medium_long_context_deterministic",
        "messages": [
            {
                "role": "user",
                "content": build_long_context_prompt(),
            }
        ],
    })

    if len(prompts) != 12:
        raise RuntimeError("expected exactly 12 prompts")

    return prompts


def post_chat_completion(url, payload, timeout):
    """
    Send one chat-completions request and return the parsed JSON response.
    Raises an exception on transport, HTTP, or malformed-response errors.
    """
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("response JSON is not an object")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response missing non-empty choices array")

    first_choice = choices[0]
    if not isinstance(first_choice, dict) or "message" not in first_choice:
        raise ValueError("response choice missing message object")

    usage = data.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("response missing usage object")

    if "prompt_tokens" not in usage:
        raise ValueError("response usage missing prompt_tokens")
    if "completion_tokens" not in usage and "output_tokens" not in usage:
        raise ValueError("response usage missing completion_tokens/output_tokens")

    return data


def extract_usage(data):
    """
    Extract prompt_tokens and completion_tokens from an OpenAI-compatible
    chat-completions response.
    """
    usage = data["usage"]
    prompt_tokens = int(usage["prompt_tokens"])
    if "completion_tokens" in usage:
        completion_tokens = int(usage["completion_tokens"])
    else:
        completion_tokens = int(usage["output_tokens"])
    return prompt_tokens, completion_tokens


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Collect a representative GLM-5.3 MoE expert-routing profile by "
            "sending 12 diverse prompts to an OpenAI-compatible server."
        )
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:30000/v1/chat/completions",
        help="OpenAI-compatible chat-completions URL",
    )
    parser.add_argument(
        "--model",
        default="glm-5.3",
        help="model name to send in the request payload",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=220,
        help="maximum completion tokens per request",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="per-request timeout in seconds",
    )
    args = parser.parse_args()

    if args.max_tokens <= 0:
        print("error: --max-tokens must be positive", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("error: --timeout must be positive", file=sys.stderr)
        return 2

    prompts = build_prompts()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_time_s = 0.0
    decode_tps_values = []
    failures = 0

    for index, prompt in enumerate(prompts, start=1):
        # 1-based indexing: even prompts use greedy decoding, odd prompts use
        # sampled decoding. This profiles both greedy and sampled trajectories.
        temperature = 0.0 if index % 2 == 0 else 0.6

        payload = {
            "model": args.model,
            "messages": prompt["messages"],
            "max_tokens": args.max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        start = time.perf_counter()
        try:
            data = post_chat_completion(args.url, payload, args.timeout)
            elapsed_s = time.perf_counter() - start
            prompt_tokens, completion_tokens = extract_usage(data)

            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            total_time_s += elapsed_s

            tok_s = completion_tokens / elapsed_s if elapsed_s > 0.0 else 0.0
            decode_tps_values.append(tok_s)

            print(
                "[{index:02d}/12] {name} temp={temperature:.1f} "
                "prompt_tokens={prompt_tokens} "
                "completion_tokens={completion_tokens} "
                "elapsed_s={elapsed_s:.3f} "
                "tok/s={tok_s:.2f}".format(
                    index=index,
                    name=prompt["name"],
                    temperature=temperature,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    elapsed_s=elapsed_s,
                    tok_s=tok_s,
                ),
                flush=True,
            )
        except Exception as exc:
            elapsed_s = time.perf_counter() - start
            total_time_s += elapsed_s
            failures += 1
            print(
                "[{index:02d}/12] {name} FAILED elapsed_s={elapsed_s:.3f} "
                "error={error}".format(
                    index=index,
                    name=prompt["name"],
                    elapsed_s=elapsed_s,
                    error=str(exc),
                ),
                file=sys.stderr,
                flush=True,
            )

    avg_decode_tps = (
        sum(decode_tps_values) / len(decode_tps_values)
        if decode_tps_values
        else 0.0
    )

    print(
        "SUMMARY "
        "total_prompt_tokens={total_prompt_tokens} "
        "total_completion_tokens={total_completion_tokens} "
        "total_time_s={total_time_s:.3f} "
        "avg_decode_tps={avg_decode_tps:.2f}".format(
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_time_s=total_time_s,
            avg_decode_tps=avg_decode_tps,
        ),
        flush=True,
    )

    if failures:
        print(
            "error: {failures} request(s) failed".format(failures=failures),
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
