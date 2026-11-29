# Contrib ops: domains and shape inference

## Problem

ONNX Runtime exports (ORT GenAI, the ORT transformer optimizer) use contrib
ops: `com.microsoft.*` and a few in the default domain
(`SimplifiedLayerNormalization`). Two things went wrong with them:

- The lowering registry was keyed by op type only. A contrib op named like an
  ONNX op (`com.microsoft.Gelu`, `Pad`, `Range`, `GatherND`, `Attention`) took
  the ONNX lowering even where the semantics differ, and an ONNX op in an
  unknown domain took ours.
- ONNX shape inference has no schema for contrib ops, so their outputs stay
  untyped and every value behind them loses its shape. A model without
  `value_info` failed far behind the op ("requires static shapes").

## Options

- **Keep the registry by op type, check the domain in each lowering.** Every
  lowering would repeat the check; forgetting it is silent.
- **Derive domains at run time from the onnx/ORT schemas.** No code to write
  per op, but the compiler would depend on the installed ORT's schema list.
- **Explicit domains per registration** (chosen).
- For typing: **run each contrib op's lowering on its inputs** and read the
  output types from the IR op. Lowerings expect typed outputs and the
  initializers of the whole graph, so this needs a second lowering mode.
- **Typing rules per contrib op** (chosen), as ORT's `symbolic_shape_infer.py`
  does.

## Decision

- `register_lowering(op_type, domains=...)` keys the registry by
  `(domain, op_type)`, with `ai.onnx` as the default domain `""`. Contrib
  lowerings name `MICROSOFT_DOMAIN`; ops verified in both domains name both.
  The domains were derived once from the onnx 1.23 / ORT 1.27 schemas and are
  written in the code.
- `contrib_shape_inference.py` holds rules `(domain, op_type) -> output types`
  that keep `dim_param`s. `prepare_onnx_model` alternates them with ONNX shape
  inference until nothing changes; a value that already has a `value_info` or
  graph output entry without a complete type is completed in place.

## Consequences

- A contrib op in the wrong domain is an `Unsupported op <domain>.<op>`.
- A new contrib op needs `domains=(MICROSOFT_DOMAIN,)` and, so that types
  flow behind it in models without `value_info`, a rule in
  `contrib_shape_inference.py` (AGENTS.md, "Adding an operator").
- Lowerings registered for two domains receive both. Where the variants
  differ (`com.microsoft.Attention` vs. ONNX `Attention`, the output lists of
  `Unique`), the lowering has to tell them apart; it does not consult the
  domain yet.
- Rules cover the ops ORT GenAI exports use; others still rely on the model's
  `value_info`.
