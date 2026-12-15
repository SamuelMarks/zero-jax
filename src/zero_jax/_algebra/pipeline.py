"""Cumulative covariant ProvenGraph verification, optimization, and FrozenLogicalGraph lowering pipeline."""

from __future__ import annotations

import math
from collections.abc import Mapping

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue
from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    Err,
    FrozenLogicalGraph,
    FullyVerifiedPhase,
    GraphCycleDiagnosticError,
    Invalid,
    LogicalGraph,
    NodeId,
    Ok,
    ProvenGraph,
    Result,
    SchemaValidationBatchError,
    ShardingValidationBatchError,
    freeze_graph,
    prove_acyclic_sorted,
    prove_fully_verified,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)

from zero_jax._algebra.errors import IrUpstreamDomainFault, ZeroJaxDomainError


def prove_jax_graph_acyclic(
    graph: LogicalGraph,
) -> Result[ZeroJaxDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Prove that ``graph`` is a topologically sorted DAG, returning ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        graph: Traced ``LogicalGraph`` produced by ``jit`` or stage lowering.

    Returns:
        Result[ZeroJaxDomainError, ProvenGraph[AcyclicSortedPhase]]: ``Ok`` acyclic proof or ``Err``.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_nodes = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamDomainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_nodes,
                    message=str(acyclic_res.error),
                )
            )
        )
    return Ok(acyclic_res.value)


def optimize_proven_jax_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Run ``ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`` (shape/constant prop + CSE + DCE) on ``proven``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        ProvenGraph[AcyclicSortedPhase]: Optimized acyclic graph proof witness.
    """
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(proven)


def upgrade_jax_graph_schema(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[ZeroJaxDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade ``ProvenGraph[AcyclicSortedPhase]`` to cumulative ``ProvenGraph[AcyclicAndSchemaPhase]``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        Result[ZeroJaxDomainError, ProvenGraph[AcyclicAndSchemaPhase]]: ``Ok`` schema-verified proof or ``Err``.
    """
    schema_val = upgrade_to_schema_valid(proven)
    if isinstance(schema_val, Invalid):
        return Err(IrUpstreamDomainFault(SchemaValidationBatchError(diagnostics=schema_val.errors)))
    return Ok(schema_val.value)


def upgrade_jax_graph_sharding(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[ZeroJaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade ``ProvenGraph[AcyclicAndSchemaPhase]`` to cumulative ``ProvenGraph[AcyclicSchemaShardingPhase]``.

    Args:
        proven: Acyclic and schema-valid graph proof witness.

    Returns:
        Result[ZeroJaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]: ``Ok`` sharding-verified proof or ``Err``.
    """
    sharding_val = upgrade_to_sharding_valid(proven)
    if isinstance(sharding_val, Invalid):
        return Err(IrUpstreamDomainFault(ShardingValidationBatchError(diagnostics=sharding_val.errors)))
    return Ok(sharding_val.value)


def compile_verified_jax_graph(
    graph: LogicalGraph,
) -> Result[ZeroJaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Execute acyclic proof, canonical IR optimization, schema verification, and sharding verification.

    Args:
        graph: Candidate ``LogicalGraph`` to verify and optimize.

    Returns:
        Result[ZeroJaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]: ``Ok`` cumulative proof or ``Err``.
    """
    acyclic_res = prove_jax_graph_acyclic(graph)
    if isinstance(acyclic_res, Err):
        return acyclic_res
    optimized = optimize_proven_jax_graph(acyclic_res.value)
    schema_res = upgrade_jax_graph_schema(optimized)
    if isinstance(schema_res, Err):
        return schema_res
    return upgrade_jax_graph_sharding(schema_res.value)


def prove_jax_graph_fully_verified(
    graph: LogicalGraph,
) -> Result[ZeroJaxDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Prove all four cumulative IR phases (Acyclic, Schema, Sharding, Grounding) on ``graph``.

    Args:
        graph: Candidate ``LogicalGraph`` to certify to ``FullyVerifiedPhase``.

    Returns:
        Result[ZeroJaxDomainError, ProvenGraph[FullyVerifiedPhase]]: ``Ok`` fully-verified witness or ``Err``.
    """
    verified = prove_fully_verified(graph)
    if isinstance(verified, Err):
        return Err(IrUpstreamDomainFault(verified.error))
    return Ok(verified.value)


def evaluate_proven_jax_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
    inputs: Mapping[str, InterpreterValue | OpValue],
) -> dict[str, InterpreterValue]:
    """Evaluate a certified ``ProvenGraph`` against concrete inputs via ``ZERO_JAX_INTERPRETER_BACKEND``.

    Args:
        proven: Certified ``ProvenGraph`` (including ``FullyVerifiedPhase`` by covariance).
        inputs: Mapping from graph input IDs to backend buffers or scalars.

    Returns:
        dict[str, InterpreterValue]: Evaluated output node map.
    """
    from zero_jax.api._graph_eval import evaluate_jax_graph

    return evaluate_jax_graph(proven, inputs)


def freeze_jax_graph(graph: LogicalGraph) -> FrozenLogicalGraph:
    """Freeze a mutable ``LogicalGraph`` into an immutable, hashable ``FrozenLogicalGraph``.

    Args:
        graph: Mutable ``LogicalGraph`` instance.

    Returns:
        FrozenLogicalGraph: Immutable ``FrozenLogicalGraph`` supporting ``FROZEN_LOGICAL_GRAPH_EQ`` and ``FROZEN_LOGICAL_GRAPH_HASH``.
    """
    return freeze_graph(graph)


def render_frozen_graph_ir(
    frozen: FrozenLogicalGraph,
    dialect: str = "stablehlo",
) -> str:
    """Render a deterministic textual IR representation of an immutable ``FrozenLogicalGraph``.

    Args:
        frozen: Immutable ``FrozenLogicalGraph`` to render.
        dialect: Target textual dialect label (e.g. ``"stablehlo"`` or ``"hlo"``).

    Returns:
        str: Deterministic multi-line IR module string.
    """
    mod_name = frozen.name or "jit_lowered"
    lines: list[str] = [f"module @{mod_name} attributes {{dialect = {dialect!r}}} {{"]
    for _node_id, node in frozen.nodes:
        in_list = ", ".join(f"%{inp}" for inp in node.inputs)
        shape_txt = "x".join(str(d) for d in node.shape_metadata) if node.shape_metadata else "scalar"
        lines.append(f"  %{node.id} = {dialect}.{node.op_type.lower()}({in_list}) : tensor<{shape_txt}>")
    out_list = ", ".join(f"%{out_id}" for out_id in frozen.outputs)
    lines.append(f"  return {out_list}")
    lines.append("}")
    return "\n".join(lines)


def estimate_frozen_graph_cost(frozen: FrozenLogicalGraph) -> dict[str, float]:
    """Compute deterministic static FLOP and memory access estimates from a ``FrozenLogicalGraph``.

    Args:
        frozen: Immutable ``FrozenLogicalGraph`` to analyze.

    Returns:
        dict[str, float]: Cost dictionary containing ``"flops"`` and ``"bytes accessed"``.
    """
    flops = 0.0
    bytes_accessed = 0.0
    for _node_id, node in frozen.nodes:
        raw_shape = node.shape_metadata or ()
        dims = tuple(int(d) for d in raw_shape if isinstance(d, int) and d > 0)
        elems = float(math.prod(dims)) if dims else 1.0
        if node.op_type != "Input":
            flops += elems
        bytes_accessed += elems * 4.0
    return {"flops": flops, "bytes accessed": bytes_accessed}


__all__ = [
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "FrozenLogicalGraph",
    "FullyVerifiedPhase",
    "ProvenGraph",
    "compile_verified_jax_graph",
    "estimate_frozen_graph_cost",
    "evaluate_proven_jax_graph",
    "freeze_jax_graph",
    "optimize_proven_jax_graph",
    "prove_jax_graph_acyclic",
    "prove_jax_graph_fully_verified",
    "render_frozen_graph_ir",
    "upgrade_jax_graph_schema",
    "upgrade_jax_graph_sharding",
]
