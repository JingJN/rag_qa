from __future__ import annotations

import itertools
import json


MODEL_INPUT_PER_1M = 0.15
MODEL_OUTPUT_PER_1M = 0.60
EMBEDDING_PER_1M = 0.02
RERANKER_PER_1K = 0.0005


def estimate_cost(top_k: int, reranker: bool, temperature: float, calls: int = 1000) -> dict[str, float | int | bool]:
    avg_query_tokens = 45
    avg_chunk_tokens = 180
    avg_history_tokens = 220
    avg_output_tokens = 170 + int(temperature * 30)
    input_tokens = calls * (avg_query_tokens + avg_history_tokens + top_k * avg_chunk_tokens)
    output_tokens = calls * avg_output_tokens
    embedding_tokens = calls * avg_query_tokens
    rerank_cost = calls / 1000 * RERANKER_PER_1K * top_k if reranker else 0.0
    total = (
        input_tokens / 1_000_000 * MODEL_INPUT_PER_1M
        + output_tokens / 1_000_000 * MODEL_OUTPUT_PER_1M
        + embedding_tokens / 1_000_000 * EMBEDDING_PER_1M
        + rerank_cost
    )
    return {
        "top_k": top_k,
        "reranker": reranker,
        "temperature": temperature,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "cost_per_1000_calls_usd": round(total, 4),
    }


def sensitivity_table() -> list[dict[str, float | int | bool]]:
    rows = []
    for top_k, reranker, temperature in itertools.product([3, 4, 6], [False, True], [0.0, 0.2, 0.7]):
        rows.append(estimate_cost(top_k, reranker, temperature))
    return rows


def main() -> None:
    print(json.dumps(sensitivity_table(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
