"""GA optimizer using deap. Single-objective (IS Sharpe fitness).

Population 60, 20 generations, cxBlend crossover, mutGaussian mutation,
tournament selection (size=3), elitism (top 3 carried over).
Seeds initial population with current config.
Checkpoints every 5 generations.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
from typing import Callable

import numpy as np
from deap import base, creator, tools

from src.optimization.fitness import compute_fitness, fitness_breakdown
from src.optimization.is_only_evaluator import (
    ApplyParamsFn,
    EvaluationError,
    ISOnlyEvaluator,
)
from src.optimization.param_space import (
    BOUNDS,
    PARAM_NAMES,
    PARAM_SPACE,
    decode_genome,
    encode_defaults,
    encode_from_params,
    params_from_config,
)

logger = logging.getLogger(__name__)


if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)


def inject_ga_params(base_config, params):
    cfg = copy.deepcopy(base_config)
    cfg.setdefault("exits", {}).update(params)
    return cfg


def run_ga(
    evaluator: ISOnlyEvaluator,
    apply_fn: ApplyParamsFn = inject_ga_params,
    population_size: int = 60,
    generations: int = 20,
    seed: int = 42,
    elitism_count: int = 3,
    cx_prob: float = 0.7,
    mut_prob: float = 0.3,
    mut_indpb: float = 0.3,
    checkpoint_dir: str = "results/ga",
    window_name: str = "default",
    base_config: dict | None = None,
):
    """Run the GA optimization loop for a single window using IS-only fitness.

    Returns: (population, generation_log, all_evals)
    """
    random.seed(seed)
    np.random.seed(seed)

    out_dir = os.path.join(checkpoint_dir, window_name)
    os.makedirs(out_dir, exist_ok=True)

    toolbox = _build_toolbox(mut_indpb)

    pop = toolbox.population(n=population_size)

    seed_genome = (
        encode_defaults()
        if base_config is None
        else encode_from_params(params_from_config(base_config))
    )
    seed_ind = creator.Individual(seed_genome)
    pop[0] = seed_ind

    log = []
    all_evals = []

    for gen in range(generations + 1):
        attempted = failed = 0
        for ind in pop:
            if not ind.fitness.valid:
                params = decode_genome(ind)

                attempted += 1
                try:
                    is_metrics = evaluator.evaluate(params, apply_fn=apply_fn)
                except EvaluationError as exc:
                    logger.error("Candidate has no result: %s", exc)
                    failed, last_error, is_metrics = failed + 1, exc, {}

                fitness_val = compute_fitness(is_metrics)
                ind.fitness.values = (fitness_val,)

                breakdown = fitness_breakdown(is_metrics)
                is_trade_inputs = is_metrics.get("_is_trade_inputs") or is_metrics.get(
                    "is_trade_inputs"
                )
                all_evals.append(
                    {
                        "gen": gen,
                        "params": params,
                        **breakdown,
                        "candidate_id": is_metrics.get("_candidate_id")
                        or is_metrics.get("candidate_id"),
                        "is_raw_sharpe": is_trade_inputs.raw_sr
                        if is_trade_inputs
                        else is_metrics.get("raw_sharpe"),
                        "is_raw_sharpe_undefined_reason": (
                            is_trade_inputs.undefined_reason
                            if is_trade_inputs
                            else None
                        ),
                    }
                )

        if failed and failed == attempted:
            raise RuntimeError(
                f"All {failed} new candidates in generation {gen} failed. "
                f"Last error: {last_error}"
            ) from last_error

        fits = [ind.fitness.values[0] for ind in pop]
        gen_stats = {
            "gen": gen,
            "best": round(max(fits), 4),
            "mean": round(np.mean(fits), 4),
            "worst": round(min(fits), 4),
            "std": round(np.std(fits), 4),
            "evals": getattr(evaluator, "eval_count", 0),
            "cache_hits": getattr(evaluator, "cache_hits", 0),
        }
        log.append(gen_stats)
        logger.info(
            "Gen %d: best=%.4f mean=%.4f (evals=%d, cache=%d)",
            gen,
            gen_stats["best"],
            gen_stats["mean"],
            gen_stats["evals"],
            gen_stats["cache_hits"],
        )

        if gen == generations:
            break

        elites = sorted(pop, key=lambda i: i.fitness.values[0], reverse=True)[
            :elitism_count
        ]
        offspring = toolbox.select(pop, len(pop) - elitism_count)
        offspring = list(map(toolbox.clone, offspring))

        for i in range(1, len(offspring), 2):
            if i < len(offspring) and random.random() < cx_prob:
                offspring[i - 1], offspring[i] = toolbox.mate(
                    offspring[i - 1], offspring[i]
                )
                del offspring[i - 1].fitness.values
                del offspring[i].fitness.values

        for i in range(len(offspring)):
            if random.random() < mut_prob:
                (offspring[i],) = toolbox.mutate(offspring[i])
                del offspring[i].fitness.values

        pop[:] = elites + offspring

        if gen > 0 and gen % 5 == 0:
            _save_checkpoint(pop, log, gen, out_dir)

    return pop, log, all_evals


def _build_toolbox(mut_indpb: float) -> base.Toolbox:
    toolbox = base.Toolbox()

    def _gen():
        return [random.uniform(lo, hi) for lo, hi in BOUNDS]

    toolbox.register("attr", _gen)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.attr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register(
        "mutate",
        tools.mutGaussian,
        mu=[0.0] * len(BOUNDS),
        sigma=[(hi - lo) * 0.15 for lo, hi in BOUNDS],
        indpb=mut_indpb,
    )
    toolbox.register("select", tools.selTournament, tournsize=3)

    return toolbox


def _save_checkpoint(pop, log, gen, out_dir):
    path = os.path.join(out_dir, f"checkpoint_gen{gen}.json")
    population = [
        {"genes": list(ind), "fitness": list(ind.fitness.values)} for ind in pop
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {"population": population, "log": log, "gen": gen},
            f,
            default=lambda value: value.item(),
        )
    logger.info("Checkpoint saved: %s", path)
