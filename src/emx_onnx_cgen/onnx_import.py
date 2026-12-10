from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import onnx
import numpy as np
from onnx import helper, numpy_helper, shape_inference
from onnx.reference import ReferenceEvaluator

from shared.scalar_types import ScalarType

from .contrib_shape_inference import drop_unknown_value_info, infer_contrib_shapes
from .dtypes import scalar_type_from_onnx
from .errors import ShapeInferenceError, UnsupportedOpError
from .contrib_layouts import reshape_flat_matmul_nbits_params
from .node_paths import node_path, stamp_node_paths
from .symbolic_shapes import infer_dim_param_shapes, infer_symbolic_shapes
from .sparse_inputs import dense_array, expand_sparse_inputs
from .ir.model import (
    Graph,
    Initializer,
    Node,
    SequenceType,
    TensorType,
    Value,
    ValueType,
)

_UNKNOWN_DIM = -1


def _normalize_initializer_data(dtype: ScalarType, data: object) -> np.ndarray:
    if isinstance(data, onnx.SparseTensorProto):
        array = dense_array(data)
    elif isinstance(data, onnx.TensorProto):
        array = numpy_helper.to_array(data)
    elif isinstance(data, np.ndarray):
        array = data
    else:
        array = np.array(data)
    return array.astype(dtype.np_dtype, copy=False)


def _format_elem_type(elem_type: int) -> str:
    try:
        name = onnx.TensorProto.DataType.Name(elem_type)
    except ValueError:
        name = "UNKNOWN"
    return f"{elem_type} ({name})"


def _unsupported_value_type(value_info: onnx.ValueInfoProto) -> UnsupportedOpError:
    value_kind = value_info.type.WhichOneof("value")
    if value_kind is None:
        value_kind = "unknown"
    return UnsupportedOpError(
        f"Unsupported value type '{value_kind}' for '{value_info.name}'. "
        "Hint: export the model with tensor inputs/outputs."
    )


def _tensor_type_from_proto(
    tensor_type: onnx.TypeProto.Tensor,
    name: str,
    *,
    dim_param_override: tuple[str | None, ...] | None = None,
) -> TensorType:
    if not tensor_type.HasField("elem_type"):
        raise ShapeInferenceError(f"Missing elem_type for tensor '{name}'")
    dtype = scalar_type_from_onnx(tensor_type.elem_type)
    if dtype is None:
        raise UnsupportedOpError(
            "Unsupported elem_type "
            f"{_format_elem_type(tensor_type.elem_type)} for tensor '{name}'."
        )
    shape = []
    dim_params = []
    for dim_index, dim in enumerate(tensor_type.shape.dim):
        dim_param = dim.dim_param if dim.HasField("dim_param") else ""
        if (
            dim_param_override is not None
            and dim_index < len(dim_param_override)
            and dim_param_override[dim_index]
        ):
            dim_param = dim_param_override[dim_index] or ""
        dim_params.append(dim_param or None)
        if not dim.HasField("dim_value"):
            if dim_param:
                shape.append(_UNKNOWN_DIM)
                continue
            synthetic_dim_param = f"{name}_dim_{dim_index}"
            dim_params[-1] = synthetic_dim_param
            shape.append(_UNKNOWN_DIM)
            continue
        shape.append(dim.dim_value)
    return TensorType(
        dtype=dtype,
        shape=tuple(shape),
        dim_params=tuple(dim_params),
    )


def _value_type(
    value_info: onnx.ValueInfoProto,
    *,
    dim_param_override: tuple[str | None, ...] | None = None,
) -> ValueType:
    value_kind = value_info.type.WhichOneof("value")
    if value_kind == "tensor_type":
        return _tensor_type_from_proto(
            value_info.type.tensor_type,
            value_info.name,
            dim_param_override=dim_param_override,
        )
    if value_kind == "optional_type":
        elem_type = value_info.type.optional_type.elem_type
        elem_kind = elem_type.WhichOneof("value")
        if elem_kind == "tensor_type":
            tensor_type = _tensor_type_from_proto(
                elem_type.tensor_type,
                value_info.name,
                dim_param_override=dim_param_override,
            )
            return TensorType(
                dtype=tensor_type.dtype,
                shape=tensor_type.shape,
                dim_params=tensor_type.dim_params,
                is_optional=True,
            )
        if elem_kind == "sequence_type":
            sequence_elem = elem_type.sequence_type.elem_type
            if sequence_elem.WhichOneof("value") != "tensor_type":
                raise UnsupportedOpError(
                    f"Unsupported optional element type '{elem_kind}' for '{value_info.name}'. "
                    "Hint: export the model with optional tensor or optional sequence<tensor<...>> inputs/outputs."
                )
            return SequenceType(
                elem=_tensor_type_from_proto(
                    sequence_elem.tensor_type,
                    value_info.name,
                    dim_param_override=dim_param_override,
                ),
                is_optional=True,
            )
        raise UnsupportedOpError(
            f"Unsupported optional element type '{elem_kind}' for '{value_info.name}'. "
            "Hint: export the model with optional tensor or optional sequence<tensor<...>> inputs/outputs."
        )
    if value_kind == "sequence_type":
        elem_type = value_info.type.sequence_type.elem_type
        if elem_type.WhichOneof("value") != "tensor_type":
            raise UnsupportedOpError(
                f"Unsupported sequence element type '{elem_type.WhichOneof('value')}' for '{value_info.name}'. "
                "Hint: export the model with sequence<tensor<...>> inputs/outputs."
            )
        return SequenceType(
            elem=_tensor_type_from_proto(
                elem_type.tensor_type,
                value_info.name,
                dim_param_override=dim_param_override,
            )
        )
    raise _unsupported_value_type(value_info)


def _values(
    value_infos: Iterable[onnx.ValueInfoProto],
    *,
    dim_param_by_name: Mapping[str, tuple[str | None, ...]] | None = None,
) -> tuple[Value, ...]:
    dim_param_by_name = dim_param_by_name or {}
    return tuple(
        Value(
            name=vi.name,
            type=_value_type(vi, dim_param_override=dim_param_by_name.get(vi.name)),
        )
        for vi in value_infos
    )


def _collect_dim_params(
    value_infos: Iterable[onnx.ValueInfoProto],
) -> dict[str, tuple[str | None, ...]]:
    dim_params: dict[str, tuple[str | None, ...]] = {}
    for value_info in value_infos:
        value_kind = value_info.type.WhichOneof("value")
        if value_kind == "tensor_type":
            tensor_type = value_info.type.tensor_type
        elif value_kind == "optional_type":
            elem_type = value_info.type.optional_type.elem_type
            if elem_type.WhichOneof("value") != "tensor_type":
                continue
            tensor_type = elem_type.tensor_type
        else:
            continue
        dims = []
        for dim in tensor_type.shape.dim:
            dim_param = dim.dim_param if dim.HasField("dim_param") else ""
            dims.append(dim_param or None)
        if any(dims):
            dim_params[value_info.name] = tuple(dims)
    return dim_params


def _value_info_complete(value_info: onnx.ValueInfoProto) -> bool:
    value_kind = value_info.type.WhichOneof("value")
    if value_kind == "tensor_type":
        tensor_type = value_info.type.tensor_type
    elif value_kind == "optional_type":
        elem_type = value_info.type.optional_type.elem_type
        if elem_type.WhichOneof("value") != "tensor_type":
            return False
        tensor_type = elem_type.tensor_type
    else:
        return False
    if not tensor_type.HasField("elem_type"):
        return False
    if not tensor_type.HasField("shape"):
        return False
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            continue
        if dim.HasField("dim_param"):
            continue
        return False
    return True


def _needs_shape_inference(model: onnx.ModelProto) -> bool:
    graph = model.graph
    value_info_by_name = {
        value_info.name: value_info for value_info in graph.value_info
    }
    output_names = {value_info.name for value_info in graph.output}
    initializer_names = {initializer.name for initializer in graph.initializer}
    initializer_names.update(
        sparse_init.values.name for sparse_init in graph.sparse_initializer
    )
    for node in graph.node:
        for output in node.output:
            if not output:
                continue
            if output in output_names or output in value_info_by_name:
                continue
            return True
    for value_info in graph.value_info:
        if not _value_info_complete(value_info):
            return True
    for value_info in graph.output:
        if not _value_info_complete(value_info):
            return True
    for value_info in graph.input:
        if value_info.name in initializer_names:
            continue
        if not _value_info_complete(value_info):
            return True
    return False


def _initializer(value: onnx.TensorProto) -> Initializer:
    dtype = scalar_type_from_onnx(value.data_type)
    if dtype is None:
        raise UnsupportedOpError(
            "Unsupported elem_type "
            f"{_format_elem_type(value.data_type)} for initializer '{value.name}'. "
            "Hint: export the model with float32 initializers."
        )
    data = _normalize_initializer_data(dtype, value)
    return Initializer(
        name=value.name,
        type=TensorType(
            dtype=dtype,
            shape=tuple(data.shape),
            dim_params=(None,) * len(data.shape),
        ),
        data=data,
    )


def _node_attrs(node: onnx.NodeProto) -> dict[str, Any]:
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def _find_value_info(graph: onnx.GraphProto, name: str) -> onnx.ValueInfoProto | None:
    for value_info in graph.input:
        if value_info.name == name:
            return value_info
    for value_info in graph.value_info:
        if value_info.name == name:
            return value_info
    for value_info in graph.output:
        if value_info.name == name:
            return value_info
    return None


def _tensor_shape_from_value_info(graph: onnx.GraphProto, name: str) -> tuple[int, ...]:
    value_info = _find_value_info(graph, name)
    if value_info is None:
        for initializer in graph.initializer:
            if initializer.name == name:
                return tuple(int(dim) for dim in initializer.dims)
        raise ShapeInferenceError(
            f"Missing shape for '{name}' in Scan expansion. "
            "Hint: run ONNX shape inference or export with static shapes."
        )
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        raise ShapeInferenceError(
            f"Missing shape for '{name}' in Scan expansion. "
            "Hint: run ONNX shape inference or export with static shapes."
        )
    dims: list[int] = []
    for dim in tensor_type.shape.dim:
        if not dim.HasField("dim_value"):
            raise ShapeInferenceError(
                f"Dynamic dim for '{name}' in Scan expansion. "
                "Hint: export with static shapes."
            )
        dims.append(int(dim.dim_value))
    return tuple(dims)


def _tensor_elem_type_from_value_info(graph: onnx.GraphProto, name: str) -> int:
    value_info = _find_value_info(graph, name)
    if value_info is not None:
        tensor_type = value_info.type.tensor_type
        if tensor_type.HasField("elem_type"):
            return int(tensor_type.elem_type)
    for initializer in graph.initializer:
        if initializer.name == name:
            return int(initializer.data_type)
    raise ShapeInferenceError(
        f"Missing elem_type for '{name}' in Gradient expansion. "
        "Hint: run ONNX shape inference or export with static shapes."
    )


def _scan_attr_ints(
    attrs: dict[str, Any],
    key: str,
    *,
    default: tuple[int, ...],
) -> tuple[int, ...]:
    value = attrs.get(key)
    if value is None:
        return default
    return tuple(int(item) for item in value)


def _onnx_opset_version(model: onnx.ModelProto) -> int | None:
    for opset in model.opset_import:
        if opset.domain in {"", "ai.onnx"}:
            return int(opset.version)
    return None


def _scan_expected_axis(is_opset8: bool) -> int:
    return 1 if is_opset8 else 0


def _scan_axes_and_directions(
    attrs: dict[str, object],
    *,
    num_scan_inputs: int,
    scan_output_count: int,
    is_opset8: bool,
) -> None:
    default_axis = _scan_expected_axis(is_opset8)
    scan_input_axes = _scan_attr_ints(
        attrs,
        "scan_input_axes",
        default=(default_axis,) * num_scan_inputs,
    )
    scan_output_axes = _scan_attr_ints(
        attrs,
        "scan_output_axes",
        default=(default_axis,) * scan_output_count,
    )
    scan_input_directions = _scan_attr_ints(
        attrs,
        "scan_input_directions",
        default=(0,) * num_scan_inputs,
    )
    scan_output_directions = _scan_attr_ints(
        attrs,
        "scan_output_directions",
        default=(0,) * scan_output_count,
    )
    if any(axis != default_axis for axis in scan_input_axes):
        raise UnsupportedOpError(f"Scan only supports scan_input_axes={default_axis}")
    if any(axis != default_axis for axis in scan_output_axes):
        raise UnsupportedOpError(f"Scan only supports scan_output_axes={default_axis}")
    if any(direction != 0 for direction in scan_input_directions):
        raise UnsupportedOpError("Scan only supports scan_input_directions=0")
    if any(direction != 0 for direction in scan_output_directions):
        raise UnsupportedOpError("Scan only supports scan_output_directions=0")


def _scan_sequence_length(
    graph: onnx.GraphProto,
    scan_input_names: list[str],
    *,
    is_opset8: bool,
) -> tuple[int, int | None]:
    scan_input_shapes = [
        _tensor_shape_from_value_info(graph, name) for name in scan_input_names
    ]
    if not scan_input_shapes:
        raise UnsupportedOpError("Scan requires scan inputs")
    if is_opset8:
        if any(len(shape) < 2 for shape in scan_input_shapes):
            raise UnsupportedOpError(
                "Scan opset 8 inputs must include batch and sequence dims"
            )
        batch_size = scan_input_shapes[0][0]
        sequence_len = scan_input_shapes[0][1]
        if batch_size != 1:
            raise UnsupportedOpError(
                "Scan opset 8 currently supports batch size 1 only"
            )
        if sequence_len <= 0:
            raise UnsupportedOpError("Scan requires positive sequence length")
        if any(
            shape[0] != batch_size or shape[1] != sequence_len
            for shape in scan_input_shapes
        ):
            raise UnsupportedOpError(
                "Scan inputs must share the same batch and sequence length"
            )
        return sequence_len, batch_size
    sequence_len = scan_input_shapes[0][0]
    if sequence_len <= 0:
        raise UnsupportedOpError("Scan requires positive sequence length")
    if any(shape[0] != sequence_len for shape in scan_input_shapes):
        raise UnsupportedOpError("Scan inputs must share the same sequence length")
    return sequence_len, None


def _scan_body_initializers(
    body: onnx.GraphProto,
    *,
    prefix: str,
    new_initializers: list[onnx.TensorProto],
) -> dict[str, str]:
    initializer_map: dict[str, str] = {}
    for initializer in body.initializer:
        new_name = f"{prefix}_init_{initializer.name}"
        initializer_map[initializer.name] = new_name
        array = numpy_helper.to_array(initializer)
        new_initializers.append(numpy_helper.from_array(array, name=new_name))
    return initializer_map


def _scan_state_inputs(
    graph: onnx.GraphProto,
    *,
    prefix: str,
    state_input_names: list[str],
    new_nodes: list[onnx.NodeProto],
    is_opset8: bool,
    batch_size: int | None,
) -> list[str]:
    state_names = list(state_input_names)
    if is_opset8 and state_input_names:
        for state_index, state_name in enumerate(state_input_names):
            state_shape = _tensor_shape_from_value_info(graph, state_name)
            if not state_shape:
                raise UnsupportedOpError("Scan opset 8 state inputs must be tensors")
            if batch_size is not None and state_shape[0] != batch_size:
                raise UnsupportedOpError(
                    "Scan opset 8 state inputs must match batch size"
                )
            squeezed_name = f"{prefix}_state{state_index}_squeezed"
            new_nodes.append(
                helper.make_node(
                    "Squeeze",
                    inputs=[state_name],
                    outputs=[squeezed_name],
                    name=f"{squeezed_name}_node",
                    axes=[0],
                )
            )
            state_names[state_index] = squeezed_name
    return state_names


def _emit_int_const(
    new_nodes: list[onnx.NodeProto], name: str, values: list[int]
) -> str:
    new_nodes.append(
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=[name],
            name=f"{name}_const",
            value=numpy_helper.from_array(
                np.array(list(values), dtype=np.int64), name=name
            ),
        )
    )
    return name


def _emit_slice(
    new_nodes: list[onnx.NodeProto],
    *,
    name: str,
    data: str,
    starts: list[int],
    ends: list[int],
    axes: list[int],
    opset_version: int,
) -> None:
    # Slice moved its starts/ends/axes/steps from attributes to inputs in opset 10.
    if opset_version < 10:
        new_nodes.append(
            helper.make_node(
                "Slice",
                inputs=[data],
                outputs=[name],
                name=f"{name}_node",
                starts=starts,
                ends=ends,
                axes=axes,
            )
        )
        return
    starts_c = _emit_int_const(new_nodes, f"{name}_starts", starts)
    ends_c = _emit_int_const(new_nodes, f"{name}_ends", ends)
    axes_c = _emit_int_const(new_nodes, f"{name}_axes", axes)
    new_nodes.append(
        helper.make_node(
            "Slice",
            inputs=[data, starts_c, ends_c, axes_c],
            outputs=[name],
            name=f"{name}_node",
        )
    )


def _emit_squeeze_like(
    new_nodes: list[onnx.NodeProto],
    *,
    op_type: str,
    name: str,
    data: str,
    axes: list[int],
    opset_version: int,
) -> None:
    # Squeeze/Unsqueeze moved their axes from an attribute to an input in opset 13.
    if opset_version < 13:
        new_nodes.append(
            helper.make_node(
                op_type,
                inputs=[data],
                outputs=[name],
                name=f"{name}_node",
                axes=axes,
            )
        )
        return
    axes_c = _emit_int_const(new_nodes, f"{name}_axes", axes)
    new_nodes.append(
        helper.make_node(
            op_type,
            inputs=[data, axes_c],
            outputs=[name],
            name=f"{name}_node",
        )
    )


def _scan_iteration_inputs(
    *,
    prefix: str,
    iter_index: int,
    scan_input_names: list[str],
    new_nodes: list[onnx.NodeProto],
    is_opset8: bool,
    opset_version: int,
) -> list[str]:
    scan_iter_inputs: list[str] = []
    slice_axis = _scan_expected_axis(is_opset8)
    squeeze_axes = [0, 1] if is_opset8 else [0]
    for scan_index, scan_name in enumerate(scan_input_names):
        slice_out = f"{prefix}_iter{iter_index}_scan{scan_index}_slice"
        squeeze_out = f"{prefix}_iter{iter_index}_scan{scan_index}_value"
        _emit_slice(
            new_nodes,
            name=slice_out,
            data=scan_name,
            starts=[iter_index],
            ends=[iter_index + 1],
            axes=[slice_axis],
            opset_version=opset_version,
        )
        _emit_squeeze_like(
            new_nodes,
            op_type="Squeeze",
            name=squeeze_out,
            data=slice_out,
            axes=squeeze_axes,
            opset_version=opset_version,
        )
        scan_iter_inputs.append(squeeze_out)
    return scan_iter_inputs


def _expand_scan_nodes(model: onnx.ModelProto) -> tuple[onnx.ModelProto, bool]:
    graph = model.graph
    opset_version = _onnx_opset_version(model)
    if opset_version is None:
        return model, False

    new_nodes: list[onnx.NodeProto] = []
    new_initializers: list[onnx.TensorProto] = []
    scan_index = 0
    expanded = False
    is_opset8 = opset_version <= 8

    for node in graph.node:
        if node.op_type != "Scan":
            new_nodes.append(node)
            continue

        expanded = True
        scan_index += 1
        attrs = _node_attrs(node)
        body = attrs.get("body")
        if not isinstance(body, onnx.GraphProto):
            raise UnsupportedOpError("Scan requires a body graph")
        num_scan_inputs = int(attrs.get("num_scan_inputs", 0))
        if num_scan_inputs <= 0:
            raise UnsupportedOpError("Scan requires num_scan_inputs")
        input_names = list(node.input)
        if is_opset8:
            if not input_names:
                raise UnsupportedOpError("Scan in opset 8 requires inputs")
            sequence_lens = input_names.pop(0)
            if sequence_lens:
                raise UnsupportedOpError("Scan sequence_lens input is not supported")
        num_state_inputs = len(input_names) - num_scan_inputs
        if num_state_inputs < 0:
            raise UnsupportedOpError("Scan input count is invalid")
        if len(body.input) != num_state_inputs + num_scan_inputs:
            raise UnsupportedOpError(
                "Scan body input count must match state and scan inputs"
            )
        if len(body.output) != len(node.output):
            raise UnsupportedOpError("Scan body output count must match Scan outputs")
        scan_output_count = len(node.output) - num_state_inputs
        _scan_axes_and_directions(
            attrs,
            num_scan_inputs=num_scan_inputs,
            scan_output_count=scan_output_count,
            is_opset8=is_opset8,
        )

        state_input_names = input_names[:num_state_inputs]
        scan_input_names = input_names[num_state_inputs:]
        sequence_len, batch_size = _scan_sequence_length(
            graph,
            scan_input_names,
            is_opset8=is_opset8,
        )

        prefix = node.name or f"scan_{scan_index}"
        initializer_map = _scan_body_initializers(
            body,
            prefix=prefix,
            new_initializers=new_initializers,
        )

        state_names = _scan_state_inputs(
            graph,
            prefix=prefix,
            state_input_names=state_input_names,
            new_nodes=new_nodes,
            is_opset8=is_opset8,
            batch_size=batch_size,
        )
        scan_output_buffers: list[list[str]] = [[] for _ in range(scan_output_count)]

        for iter_index in range(sequence_len):
            scan_iter_inputs = _scan_iteration_inputs(
                prefix=prefix,
                iter_index=iter_index,
                scan_input_names=scan_input_names,
                new_nodes=new_nodes,
                is_opset8=is_opset8,
                opset_version=opset_version,
            )
            name_map: dict[str, str] = {}
            for index, value in enumerate(body.input[:num_state_inputs]):
                name_map[value.name] = state_names[index]
            for index, value in enumerate(
                body.input[num_state_inputs : num_state_inputs + num_scan_inputs]
            ):
                name_map[value.name] = scan_iter_inputs[index]
            for original, mapped in initializer_map.items():
                name_map[original] = mapped

            for body_node in body.node:
                body_attrs = _node_attrs(body_node)
                mapped_inputs = [
                    name_map.get(input_name, input_name)
                    for input_name in body_node.input
                ]
                mapped_outputs: list[str] = []
                for output_name in body_node.output:
                    if not output_name:
                        mapped_outputs.append("")
                        continue
                    mapped_name = f"{prefix}_iter{iter_index}_{output_name}"
                    name_map[output_name] = mapped_name
                    mapped_outputs.append(mapped_name)
                new_nodes.append(
                    helper.make_node(
                        body_node.op_type,
                        inputs=mapped_inputs,
                        outputs=mapped_outputs,
                        name=(
                            f"{prefix}_iter{iter_index}_{body_node.name}"
                            if body_node.name
                            else ""
                        ),
                        domain=body_node.domain,
                        **body_attrs,
                    )
                )

            for index, output in enumerate(body.output[:num_state_inputs]):
                mapped_output = name_map.get(output.name)
                if mapped_output is None:
                    raise UnsupportedOpError(
                        "Scan body did not produce a required state output"
                    )
                state_names[index] = mapped_output

            for output_index, output in enumerate(
                body.output[num_state_inputs : num_state_inputs + scan_output_count]
            ):
                mapped_output = name_map.get(output.name)
                if mapped_output is None:
                    raise UnsupportedOpError(
                        "Scan body did not produce a required scan output"
                    )
                unsqueeze_out = f"{prefix}_iter{iter_index}_scanout{output_index}"
                unsqueeze_axes = [0, 1] if is_opset8 else [0]
                _emit_squeeze_like(
                    new_nodes,
                    op_type="Unsqueeze",
                    name=unsqueeze_out,
                    data=mapped_output,
                    axes=unsqueeze_axes,
                    opset_version=opset_version,
                )
                scan_output_buffers[output_index].append(unsqueeze_out)

        for index, output_name in enumerate(node.output[:num_state_inputs]):
            state_value = state_names[index]
            if is_opset8:
                expanded_state = f"{prefix}_state_output_{index}_expanded"
                new_nodes.append(
                    helper.make_node(
                        "Unsqueeze",
                        inputs=[state_value],
                        outputs=[expanded_state],
                        name=f"{expanded_state}_node",
                        axes=[0],
                    )
                )
                state_value = expanded_state
            if state_value == output_name:
                continue
            new_nodes.append(
                helper.make_node(
                    "Identity",
                    inputs=[state_value],
                    outputs=[output_name],
                    name=f"{prefix}_state_output_{index}",
                )
            )

        for output_index, output_name in enumerate(
            node.output[num_state_inputs : num_state_inputs + scan_output_count]
        ):
            buffer = scan_output_buffers[output_index]
            concat_axis = _scan_expected_axis(is_opset8)
            if len(buffer) == 1:
                new_nodes.append(
                    helper.make_node(
                        "Identity",
                        inputs=buffer,
                        outputs=[output_name],
                        name=f"{prefix}_scan_output_{output_index}",
                    )
                )
            else:
                new_nodes.append(
                    helper.make_node(
                        "Concat",
                        inputs=buffer,
                        outputs=[output_name],
                        name=f"{prefix}_scan_output_{output_index}",
                        axis=concat_axis,
                    )
                )

    if expanded:
        del graph.node[:]
        graph.node.extend(new_nodes)
        if new_initializers:
            graph.initializer.extend(new_initializers)
    return model, expanded


def _if_graph_attrs(
    node: onnx.NodeProto,
) -> tuple[onnx.GraphProto, onnx.GraphProto] | None:
    then_branch: onnx.GraphProto | None = None
    else_branch: onnx.GraphProto | None = None
    for attr in node.attribute:
        if attr.name == "then_branch" and attr.HasField("g"):
            then_branch = attr.g
        if attr.name == "else_branch" and attr.HasField("g"):
            else_branch = attr.g
    if then_branch is None or else_branch is None:
        return None
    return then_branch, else_branch


def _value_info_kind(value_info: onnx.ValueInfoProto) -> str | None:
    value_kind = value_info.type.WhichOneof("value")
    if value_kind == "tensor_type":
        return "tensor"
    if value_kind == "sequence_type":
        return "sequence"
    if value_kind != "optional_type":
        return None
    elem_kind = value_info.type.optional_type.elem_type.WhichOneof("value")
    if elem_kind == "tensor_type":
        return "optional_tensor"
    if elem_kind == "sequence_type":
        return "optional_sequence"
    return None


def _branch_output_kind(branch: onnx.GraphProto, output_name: str) -> str | None:
    for value_info in branch.output:
        if value_info.name != output_name:
            continue
        value_kind = _value_info_kind(value_info)
        if value_kind is not None:
            return value_kind
        break

    for branch_node in branch.node:
        if output_name not in branch_node.output:
            continue
        if branch_node.op_type == "SequenceConstruct":
            return "sequence"
        if branch_node.op_type == "Optional":
            if branch_node.input:
                nested_kind = _branch_output_kind(branch, branch_node.input[0])
                if nested_kind in {"sequence", "optional_sequence"}:
                    return "optional_sequence"
            for attr in branch_node.attribute:
                if attr.name != "type" or not attr.HasField("tp"):
                    continue
                elem_kind = attr.tp.WhichOneof("value")
                if elem_kind == "sequence_type":
                    return "optional_sequence"
                if elem_kind == "tensor_type":
                    return "optional_tensor"
            return "optional_tensor"
        return "tensor"
    return None


def _if_output_kind(
    graph: onnx.GraphProto,
    node_output_name: str,
    then_branch: onnx.GraphProto,
    then_output: onnx.ValueInfoProto,
    else_branch: onnx.GraphProto,
    else_output: onnx.ValueInfoProto,
) -> str | None:
    value_info = _find_value_info(graph, node_output_name)
    if value_info is not None:
        value_kind = _value_info_kind(value_info)
        if value_kind is not None:
            return value_kind
    then_kind = _branch_output_kind(then_branch, then_output.name)
    else_kind = _branch_output_kind(else_branch, else_output.name)
    if then_kind != else_kind:
        return None
    return then_kind


def _sequence_construct_inputs(
    branch: onnx.GraphProto,
    output_name: str,
) -> tuple[str, ...] | None:
    for branch_node in branch.node:
        if output_name not in branch_node.output:
            continue
        if branch_node.op_type == "Optional":
            if len(branch_node.input) == 0:
                return ()
            if len(branch_node.input) == 1:
                return _sequence_construct_inputs(branch, branch_node.input[0])
            return None
        if branch_node.op_type != "SequenceConstruct":
            if branch_node.op_type == "SequenceEmpty":
                return ()
            return None
        return tuple(branch_node.input)
    return None


def _inline_if_branch(
    branch: onnx.GraphProto,
    *,
    prefix: str,
    new_initializers: list[onnx.TensorProto],
    rename_outputs: bool = True,
    output_renames: Mapping[str, str] | None = None,
) -> tuple[list[onnx.NodeProto], dict[str, str]]:
    name_map: dict[str, str] = {}
    output_renames = output_renames or {}
    for initializer in branch.initializer:
        new_name = f"{prefix}_init_{initializer.name}"
        name_map[initializer.name] = new_name
        array = numpy_helper.to_array(initializer)
        new_initializers.append(numpy_helper.from_array(array, name=new_name))

    inlined_nodes: list[onnx.NodeProto] = []
    for node_index, branch_node in enumerate(branch.node):
        if branch_node.op_type == "Optional":
            if len(branch_node.input) == 1 and len(branch_node.output) == 1:
                mapped_input = name_map.get(branch_node.input[0], branch_node.input[0])
                name_map[branch_node.output[0]] = mapped_input
                continue
            if len(branch_node.input) == 0 and len(branch_node.output) == 1:
                elem_type: int | None = None
                for attr in branch_node.attribute:
                    if attr.name != "type" or not attr.HasField("tp"):
                        continue
                    if attr.tp.WhichOneof("value") != "sequence_type":
                        break
                    seq_elem = attr.tp.sequence_type.elem_type
                    if seq_elem.WhichOneof("value") != "tensor_type":
                        break
                    elem_type = seq_elem.tensor_type.elem_type
                    break
                if elem_type is not None:
                    inlined_nodes.append(
                        helper.make_node(
                            "SequenceEmpty",
                            inputs=[],
                            outputs=[f"{prefix}_value_{node_index}_0"],
                            name=f"{prefix}_node_{node_index}",
                            dtype=elem_type,
                        )
                    )
                    name_map[branch_node.output[0]] = f"{prefix}_value_{node_index}_0"
                    continue

        inlined = onnx.NodeProto()
        inlined.CopyFrom(branch_node)
        if inlined.name:
            inlined.name = f"{prefix}_{inlined.name}"
        else:
            inlined.name = f"{prefix}_node_{node_index}"

        del inlined.input[:]
        inlined.input.extend(name_map.get(name, name) for name in branch_node.input)

        mapped_outputs: list[str] = []
        for output_index, output_name in enumerate(branch_node.output):
            if not output_name:
                mapped_outputs.append(output_name)
                continue
            mapped = output_renames.get(output_name)
            if mapped is None:
                mapped = (
                    f"{prefix}_value_{node_index}_{output_index}"
                    if rename_outputs
                    else output_name
                )
            name_map[output_name] = mapped
            mapped_outputs.append(mapped)
        del inlined.output[:]
        inlined.output.extend(mapped_outputs)
        inlined_nodes.append(inlined)
    return inlined_nodes, name_map


def _find_producer(graph: onnx.GraphProto, output_name: str) -> onnx.NodeProto | None:
    for candidate in graph.node:
        if output_name in candidate.output:
            return candidate
    return None


@dataclass(frozen=True)
class _DimBounds:
    """The ``--input-dim`` bounds of named runtime dims (``2<=seq<=256``)."""

    lower: Mapping[str, int] = field(default_factory=dict)
    upper: Mapping[str, int] = field(default_factory=dict)

    def value_range(self, dim: onnx.TensorShapeProto.Dimension) -> tuple[float, float]:
        if dim.HasField("dim_value") and dim.dim_value >= 0:
            return float(dim.dim_value), float(dim.dim_value)
        name = dim.dim_param if dim.HasField("dim_param") else ""
        return (
            float(self.lower.get(name, 0)),
            float(self.upper.get(name, math.inf)),
        )


_NO_BOUNDS = _DimBounds()


def _constant_scalar_value(
    graph: onnx.GraphProto,
    output_name: str,
    *,
    bounds: _DimBounds = _NO_BOUNDS,
    seen: frozenset[str] = frozenset(),
) -> int | float | bool | None:
    # ``seen`` holds the names on the path to this value (a cycle guard), not
    # all visited ones: both operands of an Equal may read the same constant.
    if not output_name or output_name in seen:
        return None
    seen = seen | {output_name}

    for initializer in graph.initializer:
        if initializer.name != output_name:
            continue
        array = numpy_helper.to_array(initializer).reshape(-1)
        if array.size != 1:
            return None
        return array[0].item()

    producer = _find_producer(graph, output_name)
    if producer is None:
        return None
    if producer.op_type == "Constant":
        for attr in producer.attribute:
            if attr.name == "value_int":
                return int(attr.i)
            if attr.name == "value_float":
                return float(attr.f)
            if attr.name == "value":
                array = numpy_helper.to_array(attr.t).reshape(-1)
                if array.size == 1:
                    return array[0].item()
        return None
    if producer.op_type in {"Identity", "Cast", "CastLike"} and producer.input:
        return _constant_scalar_value(
            graph, producer.input[0], bounds=bounds, seen=seen
        )
    if producer.op_type == "Size" and len(producer.input) == 1:
        shape = _static_dims(graph, producer.input[0])
        if shape is None:
            return None
        return int(np.prod(shape, dtype=np.int64))
    if producer.op_type == "Gather" and len(producer.input) == 2:
        # One dim of a static shape: the sequence length a decode/prefill If
        # branches on (Granite's Mamba layers).
        dim = _shape_element(graph, producer, bounds=bounds, seen=seen)
        if dim is None or not dim.HasField("dim_value") or dim.dim_value < 0:
            return None
        return int(dim.dim_value)
    if producer.op_type == "Equal" and len(producer.input) == 2:
        lhs = _constant_scalar_value(graph, producer.input[0], bounds=bounds, seen=seen)
        rhs = _constant_scalar_value(graph, producer.input[1], bounds=bounds, seen=seen)
        if lhs is not None and rhs is not None:
            return bool(lhs == rhs)
        # A runtime dim whose bounds exclude the other side: a prompt of
        # ``2<=seq`` never takes the ``seq == 1`` decode branch.
        lhs_range = _scalar_range(graph, producer.input[0], bounds=bounds, seen=seen)
        rhs_range = _scalar_range(graph, producer.input[1], bounds=bounds, seen=seen)
        if lhs_range is None or rhs_range is None:
            return None
        if lhs_range[1] < rhs_range[0] or rhs_range[1] < lhs_range[0]:
            return False
        return None
    return None


def _scalar_range(
    graph: onnx.GraphProto,
    output_name: str,
    *,
    bounds: _DimBounds,
    seen: frozenset[str],
) -> tuple[float, float] | None:
    """The smallest and largest value of a constant or of one dim of a shape."""

    value = _constant_scalar_value(graph, output_name, bounds=bounds, seen=seen)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), float(value)
    if output_name in seen:
        return None
    producer = _find_producer(graph, output_name)
    if producer is None:
        return None
    seen = seen | {output_name}
    if producer.op_type in {"Identity", "Cast"} and producer.input:
        return _scalar_range(graph, producer.input[0], bounds=bounds, seen=seen)
    if producer.op_type == "Gather" and len(producer.input) == 2:
        dim = _shape_element(graph, producer, bounds=bounds, seen=seen)
        return None if dim is None else bounds.value_range(dim)
    return None


def _static_dims(graph: onnx.GraphProto, name: str) -> list[int] | None:
    dims = _declared_dims(graph, name)
    if dims is None:
        return None
    if any(not dim.HasField("dim_value") or dim.dim_value < 0 for dim in dims):
        return None
    return [int(dim.dim_value) for dim in dims]


def _declared_dims(
    graph: onnx.GraphProto, name: str
) -> list[onnx.TensorShapeProto.Dimension] | None:
    value_info = _find_value_info(graph, name)
    if value_info is None or value_info.type.WhichOneof("value") != "tensor_type":
        return None
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    return list(tensor_type.shape.dim)


def _shape_element(
    graph: onnx.GraphProto,
    gather: onnx.NodeProto,
    *,
    bounds: _DimBounds,
    seen: frozenset[str],
) -> onnx.TensorShapeProto.Dimension | None:
    """The dim ``Gather(Shape(x), i)`` reads: ``x``'s declared dim ``i``."""

    if any(attr.name == "axis" and attr.i != 0 for attr in gather.attribute):
        return None
    shape_node = _find_producer(graph, gather.input[0])
    if shape_node is None or shape_node.op_type != "Shape" or not shape_node.input:
        return None
    dims = _declared_dims(graph, shape_node.input[0])
    index = _constant_scalar_value(graph, gather.input[1], bounds=bounds, seen=seen)
    if dims is None or not isinstance(index, int) or isinstance(index, bool):
        return None
    attrs = {attr.name: attr.i for attr in shape_node.attribute}
    rank = len(dims)
    start, end = attrs.get("start", 0), attrs.get("end", rank)
    start = min(max(start + rank if start < 0 else start, 0), rank)
    end = min(max(end + rank if end < 0 else end, 0), rank)
    selected = dims[start:end]
    if not -len(selected) <= index < len(selected):
        return None
    return selected[index]


def _constant_bool_value(
    graph: onnx.GraphProto, output_name: str, bounds: _DimBounds
) -> bool | None:
    value = _constant_scalar_value(graph, output_name, bounds=bounds)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    return None


def _expand_if_node(
    graph: onnx.GraphProto,
    node: onnx.NodeProto,
    node_index: int,
    *,
    new_initializers: list[onnx.TensorProto],
    bounds: _DimBounds,
) -> list[onnx.NodeProto] | None:
    if len(node.input) != 1:
        return None
    branches = _if_graph_attrs(node)
    if branches is None:
        return None
    then_branch, else_branch = branches
    if then_branch.input or else_branch.input:
        return None
    if len(node.output) != len(then_branch.output) or len(node.output) != len(
        else_branch.output
    ):
        return None

    prefix_base = node.name or f"if_{node_index}"
    cond_name = node.input[0]
    cond_constant = _constant_bool_value(graph, cond_name, bounds)
    if cond_constant is not None:
        chosen_branch = then_branch if cond_constant else else_branch
        chosen_prefix = f"{prefix_base}_{'then' if cond_constant else 'else'}"
        chosen_output_renames = {
            chosen_branch.output[output_index].name: output_name
            for output_index, output_name in enumerate(node.output)
        }
        chosen_nodes, chosen_map = _inline_if_branch(
            chosen_branch,
            prefix=chosen_prefix,
            new_initializers=new_initializers,
            rename_outputs=False,
            output_renames=chosen_output_renames,
        )
        for output_index, output_name in enumerate(node.output):
            branch_output_name = chosen_branch.output[output_index].name
            if chosen_map.get(branch_output_name) != output_name:
                return None
        return chosen_nodes

    output_kinds = tuple(
        _if_output_kind(
            graph,
            output_name,
            then_branch,
            then_branch.output[output_index],
            else_branch,
            else_branch.output[output_index],
        )
        for output_index, output_name in enumerate(node.output)
    )
    if any(kind not in {"tensor", "optional_tensor"} for kind in output_kinds):
        return None
    if any(kind != output_kinds[0] for kind in output_kinds):
        return None

    then_nodes, then_map = _inline_if_branch(
        then_branch,
        prefix=f"{prefix_base}_then",
        new_initializers=new_initializers,
    )
    else_nodes, else_map = _inline_if_branch(
        else_branch,
        prefix=f"{prefix_base}_else",
        new_initializers=new_initializers,
    )
    select_nodes: list[onnx.NodeProto] = []
    for output_index, output_name in enumerate(node.output):
        then_name = then_map.get(then_branch.output[output_index].name)
        else_name = else_map.get(else_branch.output[output_index].name)
        if then_name is None or else_name is None:
            return None
        select_nodes.append(
            helper.make_node(
                "Where",
                inputs=[cond_name, then_name, else_name],
                outputs=[output_name],
                name=f"{prefix_base}_select_{output_index}",
            )
        )
    return [*then_nodes, *else_nodes, *select_nodes]


def _expand_if_nodes(
    model: onnx.ModelProto, bounds: _DimBounds = _NO_BOUNDS
) -> tuple[onnx.ModelProto, bool]:
    graph = model.graph
    expanded = False
    while True:
        changed = False
        new_nodes: list[onnx.NodeProto] = []
        new_initializers: list[onnx.TensorProto] = []
        for node_index, node in enumerate(graph.node):
            if node.op_type != "If":
                new_nodes.append(node)
                continue
            replacement = _expand_if_node(
                graph,
                node,
                node_index,
                new_initializers=new_initializers,
                bounds=bounds,
            )
            if replacement is None:
                new_nodes.append(node)
                continue
            new_nodes.extend(replacement)
            changed = True

        if not changed:
            break

        expanded = True
        del graph.node[:]
        graph.node.extend(new_nodes)
        if new_initializers:
            graph.initializer.extend(new_initializers)

    return model, expanded


def _expand_sequence_map_nodes(model: onnx.ModelProto) -> tuple[onnx.ModelProto, bool]:
    graph = model.graph
    new_nodes: list[onnx.NodeProto] = []
    expanded = False

    for node_index, node in enumerate(graph.node):
        if node.op_type != "SequenceMap":
            new_nodes.append(node)
            continue

        attrs = _node_attrs(node)
        body = attrs.get("body")
        if not isinstance(body, onnx.GraphProto):
            raise UnsupportedOpError("SequenceMap requires a body graph")
        if len(body.output) != len(node.output):
            raise UnsupportedOpError("SequenceMap body output count mismatch")

        prefix = node.name or f"SequenceMap_{node_index}"
        trip_name = f"{prefix}_trip_count"
        cond_name = f"{prefix}_cond"
        state_names = [f"{prefix}_state_{idx}" for idx in range(len(node.output))]

        new_nodes.append(
            helper.make_node(
                "SequenceLength",
                inputs=[node.input[0]],
                outputs=[trip_name],
                name=f"{prefix}_length",
            )
        )
        cond_init = numpy_helper.from_array(
            np.array(True, dtype=np.bool_), name=f"{cond_name}_const"
        )
        new_nodes.append(
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=[cond_name],
                name=f"{prefix}_cond",
                value=cond_init,
            )
        )

        for state_name, out_name in zip(state_names, node.output):
            out_info = _find_value_info(graph, out_name)
            if out_info is None:
                raise UnsupportedOpError(
                    "SequenceMap output type information is required"
                )
            elem_type = out_info.type.sequence_type.elem_type.tensor_type.elem_type
            new_nodes.append(
                helper.make_node(
                    "SequenceEmpty",
                    inputs=[],
                    outputs=[state_name],
                    name=f"{state_name}_empty",
                    dtype=elem_type,
                )
            )

        body_graph = onnx.GraphProto()
        body_graph.name = f"{prefix}_body"
        body_graph.input.extend(
            [
                helper.make_tensor_value_info(
                    f"{prefix}_iter", onnx.TensorProto.INT64, ()
                ),
                helper.make_tensor_value_info(
                    f"{prefix}_cond_in", onnx.TensorProto.BOOL, ()
                ),
            ]
        )
        for state_name in state_names:
            state_value_info = onnx.ValueInfoProto()
            state_value_info.name = state_name
            body_graph.input.extend([state_value_info])

        body_nodes: list[onnx.NodeProto] = [
            helper.make_node(
                "Identity",
                inputs=[f"{prefix}_cond_in"],
                outputs=[f"{prefix}_cond_out"],
                name=f"{prefix}_cond_identity",
            )
        ]

        mapped_body_inputs: list[str] = []
        for input_index, input_name in enumerate(node.input):
            mapped_name = f"{prefix}_in_{input_index}"
            input_value_info = _find_value_info(graph, input_name)
            if input_value_info is None:
                raise UnsupportedOpError(
                    "SequenceMap input type information is required"
                )
            if input_value_info.type.WhichOneof("value") == "sequence_type":
                body_nodes.append(
                    helper.make_node(
                        "SequenceAt",
                        inputs=[input_name, f"{prefix}_iter"],
                        outputs=[mapped_name],
                        name=f"{prefix}_seq_at_{input_index}",
                    )
                )
            else:
                body_nodes.append(
                    helper.make_node(
                        "Identity",
                        inputs=[input_name],
                        outputs=[mapped_name],
                        name=f"{prefix}_tensor_capture_{input_index}",
                    )
                )
            mapped_body_inputs.append(mapped_name)

        value_name_map = {
            src: dst
            for src, dst in zip(
                (value.name for value in body.input), mapped_body_inputs
            )
        }
        produced_outputs: list[str] = []
        for body_node_index, body_node in enumerate(body.node):
            cloned = onnx.NodeProto()
            cloned.CopyFrom(body_node)
            if cloned.name:
                cloned.name = f"{prefix}_{cloned.name}"
            else:
                cloned.name = f"{prefix}_body_{body_node_index}"
            del cloned.input[:]
            cloned.input.extend(
                value_name_map.get(name, name) for name in body_node.input
            )
            mapped_outputs = []
            for out_idx, out_name in enumerate(body_node.output):
                mapped_out = f"{prefix}_body_out_{body_node_index}_{out_idx}"
                value_name_map[out_name] = mapped_out
                mapped_outputs.append(mapped_out)
            del cloned.output[:]
            cloned.output.extend(mapped_outputs)
            body_nodes.append(cloned)

        for output_index, (state_name, state_out_name) in enumerate(
            zip(
                state_names,
                [f"{prefix}_state_out_{idx}" for idx in range(len(node.output))],
            )
        ):
            body_output_name = body.output[output_index].name
            mapped_output_name = value_name_map.get(body_output_name)
            if mapped_output_name is None:
                raise UnsupportedOpError(
                    "SequenceMap body output could not be resolved"
                )
            body_nodes.append(
                helper.make_node(
                    "SequenceInsert",
                    inputs=[state_name, mapped_output_name],
                    outputs=[state_out_name],
                    name=f"{prefix}_insert_{output_index}",
                )
            )
            produced_outputs.append(state_out_name)

        body_graph.node.extend(body_nodes)
        body_graph.output.extend(
            [
                helper.make_tensor_value_info(
                    f"{prefix}_cond_out", onnx.TensorProto.BOOL, ()
                )
            ]
        )
        for output_name in produced_outputs:
            value_info = onnx.ValueInfoProto()
            value_info.name = output_name
            body_graph.output.extend([value_info])

        new_nodes.append(
            helper.make_node(
                "Loop",
                inputs=[trip_name, cond_name, *state_names],
                outputs=list(node.output),
                name=f"{prefix}_loop",
                body=body_graph,
            )
        )
        expanded = True

    if expanded:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return model, expanded


def _expand_gradient_nodes(model: onnx.ModelProto) -> tuple[onnx.ModelProto, bool]:
    graph = model.graph
    new_nodes: list[onnx.NodeProto] = []
    new_initializers: list[onnx.TensorProto] = []
    expanded = False

    for node_index, node in enumerate(graph.node):
        if not (
            node.op_type == "Gradient" and node.domain == "ai.onnx.preview.training"
        ):
            new_nodes.append(node)
            continue

        attrs = _node_attrs(node)
        xs_attr = attrs.get("xs")
        y_attr = attrs.get("y")
        if not isinstance(xs_attr, (list, tuple)):
            raise UnsupportedOpError(
                "Gradient requires 'xs' attribute listing input tensor names"
            )
        if not isinstance(y_attr, (bytes, str)):
            raise UnsupportedOpError("Gradient requires string 'y' attribute")
        xs = tuple(
            item.decode("utf-8") if isinstance(item, bytes) else str(item)
            for item in xs_attr
        )
        y_name = y_attr.decode("utf-8") if isinstance(y_attr, bytes) else str(y_attr)
        if len(node.output) != len(xs):
            raise UnsupportedOpError(
                "Gradient output count must match the number of tensors in 'xs'"
            )

        grad_nodes: list[onnx.NodeProto] = []
        grad_by_value: dict[str, str] = {}

        y_shape = _tensor_shape_from_value_info(graph, y_name)
        y_elem_type = _tensor_elem_type_from_value_info(graph, y_name)
        y_dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(y_elem_type))
        seed_name = f"__grad_seed_{node_index}_{y_name}"
        new_initializers.append(
            numpy_helper.from_array(np.ones(y_shape, dtype=y_dtype), name=seed_name)
        )
        grad_by_value[y_name] = seed_name

        forward_nodes = [n for n in new_nodes if any(output for output in n.output)]
        for reverse_index, forward_node in enumerate(reversed(forward_nodes)):
            node_outputs = [output for output in forward_node.output if output]
            if len(node_outputs) != 1:
                if node_outputs:
                    raise UnsupportedOpError(
                        f"Gradient only supports single-output ops, got {forward_node.op_type}"
                    )
                continue
            grad_output_name = grad_by_value.get(node_outputs[0])
            if grad_output_name is None:
                continue

            if forward_node.op_type in {"Identity"}:
                contribution_names = [grad_output_name]
            elif forward_node.op_type in {"Add", "Sub"}:
                if len(forward_node.input) != 2:
                    raise UnsupportedOpError(
                        f"Gradient expects two inputs for {forward_node.op_type}"
                    )
                contribution_names = [grad_output_name, grad_output_name]
                if forward_node.op_type == "Sub":
                    neg_name = f"__grad_neg_{node_index}_{reverse_index}"
                    grad_nodes.append(
                        helper.make_node(
                            "Neg",
                            inputs=[grad_output_name],
                            outputs=[neg_name],
                            name=neg_name,
                        )
                    )
                    contribution_names[1] = neg_name
            elif forward_node.op_type == "Mul":
                if len(forward_node.input) != 2:
                    raise UnsupportedOpError("Gradient expects two inputs for Mul")
                left_name, right_name = forward_node.input
                left_grad = f"__grad_mul_l_{node_index}_{reverse_index}"
                right_grad = f"__grad_mul_r_{node_index}_{reverse_index}"
                grad_nodes.append(
                    helper.make_node(
                        "Mul",
                        inputs=[grad_output_name, right_name],
                        outputs=[left_grad],
                        name=left_grad,
                    )
                )
                grad_nodes.append(
                    helper.make_node(
                        "Mul",
                        inputs=[grad_output_name, left_name],
                        outputs=[right_grad],
                        name=right_grad,
                    )
                )
                contribution_names = [left_grad, right_grad]
            else:
                raise UnsupportedOpError(
                    "Gradient currently supports Add/Sub/Mul/Identity; "
                    f"got {forward_node.op_type}"
                )

            for input_name, contribution_name in zip(
                forward_node.input,
                contribution_names,
                strict=False,
            ):
                existing_name = grad_by_value.get(input_name)
                if existing_name is None:
                    grad_by_value[input_name] = contribution_name
                    continue
                accum_name = f"__grad_acc_{node_index}_{reverse_index}_{input_name}"
                grad_nodes.append(
                    helper.make_node(
                        "Add",
                        inputs=[existing_name, contribution_name],
                        outputs=[accum_name],
                        name=accum_name,
                    )
                )
                grad_by_value[input_name] = accum_name

        for output_name, x_name in zip(node.output, xs, strict=False):
            grad_name = grad_by_value.get(x_name)
            if grad_name is None:
                zero_name = f"__grad_zero_{node_index}_{x_name}"
                grad_nodes.append(
                    helper.make_node(
                        "Sub",
                        inputs=[x_name, x_name],
                        outputs=[zero_name],
                        name=zero_name,
                    )
                )
                grad_name = zero_name
            grad_nodes.append(
                helper.make_node(
                    "Identity",
                    inputs=[grad_name],
                    outputs=[output_name],
                    name=f"__grad_out_{node_index}_{output_name}",
                )
            )

        new_nodes.extend(grad_nodes)
        expanded = True

    if not expanded:
        return model, False

    del graph.node[:]
    graph.node.extend(new_nodes)
    if new_initializers:
        graph.initializer.extend(new_initializers)
    return model, True


def _constant_initializer(node: onnx.NodeProto) -> Initializer:
    if len(node.output) != 1:
        raise UnsupportedOpError("Constant must have exactly one output")
    attrs = _node_attrs(node)
    output_name = node.output[0]
    if "value" in attrs:
        tensor = attrs["value"]
        dtype = scalar_type_from_onnx(tensor.data_type)
        if dtype is None:
            raise UnsupportedOpError(
                "Unsupported elem_type "
                f"{_format_elem_type(tensor.data_type)} for Constant '{output_name}'."
            )
        data = _normalize_initializer_data(dtype, tensor)
        return Initializer(
            name=output_name,
            type=TensorType(
                dtype=dtype,
                shape=tuple(data.shape),
                dim_params=(None,) * len(data.shape),
            ),
            data=data,
        )
    if "sparse_value" in attrs:
        tensor = attrs["sparse_value"]
        dtype = scalar_type_from_onnx(tensor.values.data_type)
        if dtype is None:
            raise UnsupportedOpError(
                "Unsupported elem_type "
                f"{_format_elem_type(tensor.values.data_type)} for Constant '{output_name}'."
            )
        data = _normalize_initializer_data(dtype, tensor)
        return Initializer(
            name=output_name,
            type=TensorType(
                dtype=dtype,
                shape=tuple(data.shape),
                dim_params=(None,) * len(data.shape),
            ),
            data=data,
        )
    if "value_float" in attrs or "value_floats" in attrs:
        values = attrs.get("value_floats", attrs.get("value_float"))
        data = _normalize_initializer_data(ScalarType.F32, values)
        return Initializer(
            name=output_name,
            type=TensorType(
                dtype=ScalarType.F32,
                shape=tuple(data.shape),
                dim_params=(None,) * len(data.shape),
            ),
            data=data,
        )
    if "value_int" in attrs or "value_ints" in attrs:
        values = attrs.get("value_ints", attrs.get("value_int"))
        data = _normalize_initializer_data(ScalarType.I64, values)
        return Initializer(
            name=output_name,
            type=TensorType(
                dtype=ScalarType.I64,
                shape=tuple(data.shape),
                dim_params=(None,) * len(data.shape),
            ),
            data=data,
        )
    if "value_string" in attrs or "value_strings" in attrs:
        values = attrs.get("value_strings", attrs.get("value_string"))
        if isinstance(values, (bytes, str)):
            data = _normalize_initializer_data(ScalarType.STRING, [values])
        else:
            data = _normalize_initializer_data(ScalarType.STRING, values)
        return Initializer(
            name=output_name,
            type=TensorType(
                dtype=ScalarType.STRING,
                shape=tuple(data.shape),
                dim_params=(None,) * len(data.shape),
            ),
            data=data,
        )
    raise UnsupportedOpError(f"Constant '{output_name}' requires a value attribute")


_FLEXATTENTION_DOMAIN = "ai.onnx.preview"


def _rename_function_node(
    internal_node: onnx.NodeProto,
    rename: "Callable[[str], str]",
    prefix: str,
) -> onnx.NodeProto:
    """Clone a function-body node, rewiring its edges and nested subgraphs."""
    new_node = onnx.NodeProto()
    new_node.CopyFrom(internal_node)
    new_node.ClearField("input")
    new_node.ClearField("output")
    new_node.input.extend(rename(name) for name in internal_node.input)
    new_node.output.extend(rename(name) for name in internal_node.output)
    for attr_index, attr in enumerate(internal_node.attribute):
        if attr.type != onnx.AttributeProto.GRAPH:
            continue
        subgraph = new_node.attribute[attr_index].g
        local: dict[str, str] = {}
        for descriptor in list(subgraph.input) + list(subgraph.output):
            local[descriptor.name] = descriptor.name = prefix + descriptor.name
        for initializer in subgraph.initializer:
            local[initializer.name] = initializer.name = prefix + initializer.name

        def subgraph_rename(name: str, _local: dict[str, str] = local) -> str:
            return _local[name] if name in _local else rename(name)

        renamed = [
            _rename_function_node(child, subgraph_rename, prefix)
            for child in subgraph.node
        ]
        subgraph.ClearField("node")
        subgraph.node.extend(renamed)
    return new_node


def _expand_function_body(
    node: onnx.NodeProto, function_proto: onnx.FunctionProto, prefix: str
) -> list[onnx.NodeProto]:
    """Inline a function body for ``node``, mapping formal I/O onto its edges."""
    io_names: dict[str, str] = {}
    for index, formal in enumerate(function_proto.input):
        io_names[formal] = node.input[index] if index < len(node.input) else ""
    for index, formal in enumerate(function_proto.output):
        if index < len(node.output) and node.output[index] != "":
            io_names[formal] = node.output[index]

    def rename(name: str) -> str:
        if name in io_names:
            return io_names[name]
        if name == "":
            return ""
        return prefix + name

    return [
        _rename_function_node(child, rename, prefix) for child in function_proto.node
    ]


def _flexattention_function_proto(
    node: onnx.NodeProto,
    input_types: list[onnx.TypeProto],
    preview_version: int,
) -> onnx.FunctionProto:
    """Build the FlexAttention function body for a concrete node.

    FlexAttention is a context-dependent ONNX function: the body depends on the
    node's element types and on its ``score_mod``/``prob_mod`` subgraphs, which
    are inlined by the schema's builder. This mirrors how the official
    ``*_expanded_ver26`` reference models are produced.
    """
    schema = onnx.defs.get_schema(
        node.op_type, preview_version, domain=_FLEXATTENTION_DOMAIN
    )
    available = sorted(schema.context_dependent_function_opset_versions)
    if not available:
        raise UnsupportedOpError(
            "Unsupported op FlexAttention (no function body available)"
        )
    # Pick the newest function definition not exceeding the imported version.
    eligible = [version for version in available if version <= preview_version]
    selected = eligible[-1] if eligible else available[0]
    body = schema.get_context_dependent_function_with_opset_version(
        selected,
        node.SerializeToString(),
        [type_proto.SerializeToString() for type_proto in input_types],
    )
    if not body:
        raise UnsupportedOpError(
            "Unsupported op FlexAttention (function body unavailable for inputs)"
        )
    function_proto = onnx.FunctionProto()
    function_proto.ParseFromString(body)
    return function_proto


def _expand_flexattention_nodes(
    model: onnx.ModelProto,
) -> tuple[onnx.ModelProto, bool]:
    """Decompose ``ai.onnx.preview.FlexAttention`` into primitive ONNX ops.

    The replacement reuses the operator's context-dependent function body, which
    expands scaled dot-product attention (including GQA head expansion and any
    inlined ``score_mod``/``prob_mod`` subgraphs) into standard ops the rest of
    the pipeline already supports.
    """
    graph = model.graph
    preview_version = next(
        (
            int(opset.version)
            for opset in model.opset_import
            if opset.domain == _FLEXATTENTION_DOMAIN
        ),
        1,
    )
    new_nodes: list[onnx.NodeProto] = []
    expanded = False

    for node_index, node in enumerate(graph.node):
        if not (
            node.op_type == "FlexAttention" and node.domain == _FLEXATTENTION_DOMAIN
        ):
            new_nodes.append(node)
            continue
        if len(node.input) < 3:
            raise UnsupportedOpError(
                "FlexAttention requires query, key, and value inputs"
            )

        input_types: list[onnx.TypeProto] = []
        for input_name in node.input:
            type_proto = onnx.TypeProto()
            type_proto.tensor_type.elem_type = _tensor_elem_type_from_value_info(
                graph, input_name
            )
            input_types.append(type_proto)

        function_proto = _flexattention_function_proto(
            node, input_types, preview_version
        )
        prefix = f"_flexattn_{node_index}_"
        new_nodes.extend(_expand_function_body(node, function_proto, prefix))
        expanded = True

    if not expanded:
        return model, False

    del graph.node[:]
    graph.node.extend(new_nodes)
    return model, True


# Integer ops whose result can be evaluated at compile time when all of their
# inputs are themselves compile-time constants. This is intentionally limited to
# the operators that show up in shape arithmetic and in conditions on it (e.g.
# the decomposition of LinearAttention into Shape/Div/Concat feeding a
# ConstantOfShape, or the GQA head-count checks of the expanded Attention).
_FOLDABLE_INT_OPS = frozenset(
    {
        "Add",
        "And",
        "Cast",
        "Concat",
        "Constant",
        "Div",
        "Equal",
        "Gather",
        "Greater",
        "GreaterOrEqual",
        "Less",
        "LessOrEqual",
        "Max",
        "Min",
        "Mod",
        "Mul",
        "Neg",
        "Not",
        "Or",
        "Range",
        "Reshape",
        "Slice",
        "Squeeze",
        "Sub",
        "Unsqueeze",
        "Where",
    }
)
_FOLD_MAX_ELEMS = 4096
_MAX_SHAPE_FOLD_ROUNDS = 4


def _static_shape_from_value_info(
    value_info: onnx.ValueInfoProto,
) -> tuple[int, ...] | None:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    dims: list[int] = []
    for dim in tensor_type.shape.dim:
        if not dim.HasField("dim_value"):
            return None
        dims.append(int(dim.dim_value))
    return tuple(dims)


class _ConstantFolder:
    """Evaluates integer shape arithmetic subgraphs at import time."""

    def __init__(self, graph: onnx.GraphProto) -> None:
        self._init_map = {init.name: init for init in graph.initializer}
        self.initializer_names = frozenset(self._init_map)
        self._node_by_output: dict[str, onnx.NodeProto] = {}
        for node in graph.node:
            for output in node.output:
                if output:
                    self._node_by_output[output] = node
        self._static_shapes: dict[str, tuple[int, ...]] = {}
        for value_info in (*graph.input, *graph.value_info, *graph.output):
            shape = _static_shape_from_value_info(value_info)
            if shape is not None:
                self._static_shapes[value_info.name] = shape
        self._cache: dict[str, np.ndarray | None] = {}

    def evaluate(self, name: str) -> np.ndarray | None:
        return self._eval(name, depth=0)

    def _accept(self, array: np.ndarray | None) -> np.ndarray | None:
        if array is None:
            return None
        if array.dtype.kind not in {"i", "u", "b"}:
            return None
        if array.size > _FOLD_MAX_ELEMS:
            return None
        return array

    def _eval(self, name: str, *, depth: int) -> np.ndarray | None:
        if not name:
            return None
        if name in self._cache:
            return self._cache[name]
        if depth > 128:
            return None
        self._cache[name] = None
        result: np.ndarray | None = None
        initializer = self._init_map.get(name)
        if initializer is not None:
            result = self._accept(numpy_helper.to_array(initializer))
        else:
            node = self._node_by_output.get(name)
            if node is not None and node.op_type in {"Shape", "Size"}:
                result = self._accept(self._eval_shape(node))
            elif node is not None and node.op_type in _FOLDABLE_INT_OPS:
                outputs = self._eval_node(node, depth=depth)
                if outputs is not None:
                    for out_name, array in outputs.items():
                        self._cache[out_name] = self._accept(array)
                    return self._cache[name]
        self._cache[name] = result
        return result

    def _eval_shape(self, node: onnx.NodeProto) -> np.ndarray | None:
        if len(node.input) != 1 or not node.input[0]:
            return None
        shape = self._static_shapes.get(node.input[0])
        if shape is None:
            return None
        if node.op_type == "Size":
            return np.array(int(np.prod(shape, dtype=np.int64)), dtype=np.int64)
        rank = len(shape)
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        start = int(attrs.get("start", 0))
        if start < 0:
            start += rank
        start = max(0, min(start, rank))
        end_attr = attrs.get("end")
        end = rank if end_attr is None else int(end_attr)
        if end < 0:
            end += rank
        end = max(0, min(end, rank))
        return np.array(shape[start:end], dtype=np.int64)

    def _eval_node(
        self, node: onnx.NodeProto, *, depth: int
    ) -> dict[str, np.ndarray] | None:
        feeds: dict[str, np.ndarray] = {}
        for input_name in node.input:
            if not input_name:
                continue
            array = self._eval(input_name, depth=depth + 1)
            if array is None:
                return None
            feeds[input_name] = array
        if node.input and not feeds:
            return None
        try:
            evaluator = ReferenceEvaluator(node)
            results = evaluator.run(None, feeds)
        except Exception:  # pragma: no cover - defensive, skips folding
            return None
        outputs: dict[str, np.ndarray] = {}
        for out_name, value in zip(node.output, results):
            if not out_name:
                continue
            if not isinstance(value, np.ndarray):
                return None
            outputs[out_name] = value
        return outputs


# Inputs that determine an op's output shape, per op type. ONNX shape inference
# resolves the output statically once these are constant initializers.
_SHAPE_OPERAND_INPUTS: dict[str, tuple[int, ...]] = {
    "ConstantOfShape": (0,),
    "Expand": (1,),
    "Pad": (1, 3),
    "Range": (0, 1, 2),
    "Reshape": (1,),
    "Slice": (1, 2, 3, 4),
    "Tile": (1,),
}


def _fold_shape_operand_inputs(
    model: onnx.ModelProto,
) -> tuple[onnx.ModelProto, bool]:
    """Resolve outputs whose shape operands are computed from constants.

    ONNX shape inference (even with data propagation) does not fold integer
    arithmetic such as ``Div``, ``Sub`` or ``Gather`` on shape tensors, leaving
    e.g. the ConstantOfShape state of the expanded LinearAttention function, the
    Pad-ed mask bias or the Range-based causal mask of the expanded Attention
    function with unknown dimensions. That blocks static-shape code generation.
    Here we evaluate the shape operands (see ``_SHAPE_OPERAND_INPUTS``) at import
    time and rewire them to constant initializers so the regular shape inference
    pass can resolve the outputs statically.
    """

    graph = model.graph
    targets: list[onnx.NodeProto] = []
    value_info_map = {value_info.name: value_info for value_info in graph.value_info}
    for node in graph.node:
        if node.op_type not in _SHAPE_OPERAND_INPUTS or not node.output:
            continue
        output_info = value_info_map.get(node.output[0])
        if output_info is not None and _static_shape_from_value_info(output_info):
            continue
        targets.append(node)
    if not targets:
        return model, False

    folder = _ConstantFolder(graph)
    existing_names = {init.name for init in graph.initializer}
    existing_names.update(
        output for node in graph.node for output in node.output if output
    )
    existing_names.update(value_info.name for value_info in graph.input)
    changed = False
    resolved_outputs: set[str] = set()
    for node in targets:
        for input_index in _SHAPE_OPERAND_INPUTS[node.op_type]:
            if input_index >= len(node.input) or not node.input[input_index]:
                continue
            if node.input[input_index] in folder.initializer_names:
                continue
            values = folder.evaluate(node.input[input_index])
            if values is None:
                continue
            if node.op_type == "ConstantOfShape" and (
                values.ndim != 1 or (values < 0).any()
            ):
                continue
            # ONNX shape inference rejects non-scalar Range operands, which
            # would leave the output rank unknown; keep such operands dynamic
            # so the later symbolic shape resolution still handles them.
            if node.op_type == "Range" and values.ndim != 0:
                continue
            const_name = f"{node.output[0]}_folded_input_{input_index}"
            while const_name in existing_names:
                const_name = f"_{const_name}"
            existing_names.add(const_name)
            graph.initializer.append(numpy_helper.from_array(values, name=const_name))
            node.input[input_index] = const_name
            resolved_outputs.add(node.output[0])
            changed = True

    if not changed:
        return model, False
    # Drop the stale (dynamic) shapes of the rewired outputs, including graph
    # outputs, so the next shape inference pass recomputes them from the folded
    # constants rather than treating the leftover ``unk__N`` dim_params as
    # already resolved.
    stale = [
        value_info
        for value_info in graph.value_info
        if value_info.name in resolved_outputs
    ]
    for value_info in stale:
        graph.value_info.remove(value_info)
    for output in graph.output:
        if output.name in resolved_outputs and not _static_shape_from_value_info(
            output
        ):
            output.type.tensor_type.ClearField("shape")
    _prune_unused_nodes(graph)
    return model, True


def _collect_node_input_refs(node: onnx.NodeProto, used: set[str]) -> None:
    for input_name in node.input:
        if input_name:
            used.add(input_name)
    # Subgraphs (If/Loop/Scan bodies) may reference outer-scope values that do
    # not appear in the node's input list. Treat every name referenced at any
    # nesting level as used so pruning never deletes a producer they depend on.
    for attr in node.attribute:
        if attr.HasField("g"):
            for sub_node in attr.g.node:
                _collect_node_input_refs(sub_node, used)
        for sub_graph in attr.graphs:
            for sub_node in sub_graph.node:
                _collect_node_input_refs(sub_node, used)


def _prune_unused_nodes(graph: onnx.GraphProto) -> None:
    keep: list[bool] = [True] * len(graph.node)
    nodes = list(graph.node)
    # Iterate to a fixpoint so chains of now-dead shape arithmetic are removed.
    while True:
        used: set[str] = {output.name for output in graph.output}
        for kept, node in zip(keep, nodes):
            if kept:
                _collect_node_input_refs(node, used)
        removed_any = False
        for position, (kept, node) in enumerate(zip(keep, nodes)):
            if not kept:
                continue
            if any(output and output in used for output in node.output):
                continue
            keep[position] = False
            removed_any = True
        if not removed_any:
            break
    surviving = [node for kept, node in zip(keep, nodes) if kept]
    if len(surviving) != len(nodes):
        del graph.node[:]
        graph.node.extend(surviving)


# Ops whose output tensor always has exactly the same shape as their first
# (data) input. Used to back-propagate a declared shape to an upstream value
# that ONNX shape inference left unshaped (e.g. a Loop scan output that only
# becomes statically sized via the model's declared graph output).
_SHAPE_PRESERVING_UNARY_OPS = frozenset(
    {
        "Cast",
        "CastLike",
        "Identity",
        "Relu",
        "Ceil",
        "Floor",
        "Round",
        "Abs",
        "Neg",
        "Sqrt",
        "Exp",
        "Log",
        "Sigmoid",
        "Tanh",
        "Sign",
        "Reciprocal",
        "Erf",
        "Softplus",
        "Softsign",
        "Not",
    }
)


def _tensor_type_proto(value_info: onnx.ValueInfoProto) -> onnx.TypeProto.Tensor | None:
    if value_info.type.WhichOneof("value") != "tensor_type":
        return None
    return value_info.type.tensor_type


def _has_complete_tensor_shape(value_info: onnx.ValueInfoProto) -> bool:
    tensor_type = _tensor_type_proto(value_info)
    if tensor_type is None or not tensor_type.HasField("shape"):
        return False
    for dim in tensor_type.shape.dim:
        if not (dim.HasField("dim_value") or dim.HasField("dim_param")):
            return False
    return True


def _propagate_shapes_backward(model: onnx.ModelProto) -> tuple[onnx.ModelProto, bool]:
    """Fill missing shapes by copying a consumer's shape back to its producer.

    ONNX shape inference only flows forward, so a value feeding a shape-preserving
    unary op (e.g. a Loop scan output consumed by a final Cast to a declared graph
    output) can stay unshaped even though its consumer carries a static shape. This
    copies the consumer's shape onto such an upstream value, keeping the upstream
    value's own element type intact (Cast changes dtype but not shape).
    """
    graph = model.graph
    produced_names = {out for node in graph.node for out in node.output if out}
    value_info_by_name: dict[str, onnx.ValueInfoProto] = {}
    for value_info in graph.value_info:
        value_info_by_name[value_info.name] = value_info
    for value_info in graph.output:
        value_info_by_name.setdefault(value_info.name, value_info)

    changed = False
    progressed = True
    while progressed:
        progressed = False
        for node in graph.node:
            if node.op_type not in _SHAPE_PRESERVING_UNARY_OPS:
                continue
            if len(node.input) < 1 or len(node.output) != 1:
                continue
            source_name = node.input[0]
            consumer_name = node.output[0]
            if not source_name or not consumer_name:
                continue
            # Only fill intermediate values; never fabricate shapes for graph
            # inputs or initializers, where a missing shape means "dynamic".
            if source_name not in produced_names:
                continue
            consumer_info = value_info_by_name.get(consumer_name)
            if consumer_info is None or not _has_complete_tensor_shape(consumer_info):
                continue
            source_info = value_info_by_name.get(source_name)
            # Require an existing entry so the upstream element type is known
            # (Cast changes dtype, so we must not copy the consumer's).
            if source_info is None:
                continue
            source_tensor = _tensor_type_proto(source_info)
            if source_tensor is None or not source_tensor.HasField("elem_type"):
                continue
            if _has_complete_tensor_shape(source_info):
                continue
            source_tensor.shape.CopyFrom(consumer_info.type.tensor_type.shape)
            changed = True
            progressed = True
    return model, changed


def _maybe_infer_shapes(model: onnx.ModelProto) -> onnx.ModelProto:
    """ONNX shape inference, alternated with the contrib-op rules.

    ONNX inference stops at contrib ops (no schema); typing their outputs lets
    it continue behind them, which can type further contrib ops. A decoder
    alternates contrib and ONNX ops in every layer, so a round may get only
    one layer further; every round has to improve a type, so the node count
    bounds the rounds. Each round is a full ONNX inference pass; models whose
    export declares the contrib outputs (kept by ``--input-dim``) need few.
    """

    model = _onnx_infer_shapes(model)
    for _ in range(len(model.graph.node) + 1):
        model, typed = infer_contrib_shapes(model)
        if not typed:
            break
        # Re-infer what the improved contrib types make known.
        model = _onnx_infer_shapes(drop_unknown_value_info(model))
    return model


def _onnx_infer_shapes(model: onnx.ModelProto) -> onnx.ModelProto:
    if not _needs_shape_inference(model):
        return model
    try:
        return shape_inference.infer_shapes(model, data_prop=True)
    except Exception as exc:  # pragma: no cover - onnx inference errors
        raise ShapeInferenceError("ONNX shape inference failed") from exc


_MS_QDQ_OP_TYPES = frozenset({"QuantizeLinear", "DequantizeLinear"})


def _canonicalize_ms_qdq_nodes(model: onnx.ModelProto) -> None:
    """Move ``com.microsoft`` Q/DQ nodes into the default domain.

    The contrib ops share the standard ops' signature, but ONNX shape inference
    has no schema for them and would leave their outputs untyped. Subgraphs
    (If/Loop/Scan bodies) are rewritten too, since inference recurses into them.
    """
    opset = _onnx_opset_version(model)
    if opset is None or opset < 10:
        return
    _canonicalize_ms_qdq_graph(model.graph)


def _canonicalize_ms_qdq_graph(graph: onnx.GraphProto) -> None:
    for node in graph.node:
        if node.domain == "com.microsoft" and node.op_type in _MS_QDQ_OP_TYPES:
            node.domain = ""
        for attr in node.attribute:
            if attr.HasField("g"):
                _canonicalize_ms_qdq_graph(attr.g)
            for sub_graph in attr.graphs:
                _canonicalize_ms_qdq_graph(sub_graph)


def prepare_onnx_model(
    model: onnx.ModelProto,
    *,
    dim_param_upper_bounds: Mapping[str, int] | None = None,
    dim_param_lower_bounds: Mapping[str, int] | None = None,
) -> onnx.ModelProto:
    prepared = onnx.ModelProto()
    prepared.CopyFrom(model)
    # Before any rewrite, so that copied and inlined nodes keep their path.
    stamp_node_paths(prepared)
    _canonicalize_ms_qdq_nodes(prepared)
    reshape_flat_matmul_nbits_params(prepared)
    prepared, _ = expand_sparse_inputs(prepared)
    prepared, _ = _expand_flexattention_nodes(prepared)
    # Scan unrolling slices its scan inputs, so it needs their static shapes up
    # front. Run shape inference and fold the integer shape arithmetic that ONNX
    # leaves unresolved (e.g. the ConstantOfShape state built via Div in the
    # expanded LinearAttention function) before expanding any Scan nodes.
    prepared = _maybe_infer_shapes(prepared)
    # A folded operand can make further operands foldable (e.g. a Range over the
    # length of a Pad-ed tensor), so repeat until nothing changes.
    for _ in range(_MAX_SHAPE_FOLD_ROUNDS):
        prepared, folded = _fold_shape_operand_inputs(prepared)
        if not folded:
            break
        prepared = _maybe_infer_shapes(prepared)
    prepared, _ = _expand_scan_nodes(prepared)
    prepared, _ = _expand_if_nodes(
        prepared,
        _DimBounds(
            lower=dim_param_lower_bounds or {}, upper=dim_param_upper_bounds or {}
        ),
    )
    prepared, _ = _expand_sequence_map_nodes(prepared)
    prepared, _ = _expand_gradient_nodes(prepared)
    prepared = _maybe_infer_shapes(prepared)
    # Recover dimensions that depend on the values of runtime integer inputs
    # (e.g. AffineGrid's `size` or CenterCropPad's target `shape`), which ONNX
    # shape inference leaves dynamic. Re-run inference afterwards so the newly
    # concrete dims propagate to the remaining tensors.
    prepared, enriched = infer_symbolic_shapes(prepared)
    if enriched:
        prepared = _maybe_infer_shapes(prepared)
    # Keep named dynamic dimensions (e.g. `past_sequence_length + 1`) that ONNX
    # inference loses when they travel through shape values into a Range.
    for _ in range(_MAX_SHAPE_FOLD_ROUNDS):
        prepared, named = infer_dim_param_shapes(
            prepared,
            upper_bounds=dim_param_upper_bounds,
            lower_bounds=dim_param_lower_bounds,
        )
        if not named:
            break
        prepared = _maybe_infer_shapes(prepared)
    # Back-fill shapes that forward inference cannot reach (e.g. a Loop scan
    # output statically sized only via the declared graph output it feeds).
    prepared, back_filled = _propagate_shapes_backward(prepared)
    if back_filled:
        prepared = _maybe_infer_shapes(prepared)
    return prepared


def import_onnx(model: onnx.ModelProto, *, _prepared: bool = False) -> Graph:
    if not _prepared:
        model = prepare_onnx_model(model)
    dim_param_by_name = _collect_dim_params(
        tuple(model.graph.input) + tuple(model.graph.output)
    )
    opset_imports = tuple((opset.domain, opset.version) for opset in model.opset_import)
    graph = model.graph
    base_initializers = [_initializer(value) for value in graph.initializer]
    constant_initializers: list[Initializer] = []
    input_names = {value_info.name for value_info in graph.input}
    output_names = {value_info.name for value_info in graph.output}
    nodes: list[Node] = []
    for node in graph.node:
        if node.op_type == "Constant":
            constant_initializers.append(_constant_initializer(node))
            continue
        nodes.append(
            Node(
                op_type=node.op_type,
                name=node.name or None,
                inputs=tuple(node.input),
                outputs=tuple(node.output),
                attrs=_node_attrs(node),
                domain=node.domain or None,
                origin=node_path(node),
            )
        )
    initializers = tuple(base_initializers + constant_initializers)
    initializer_names = {initializer.name for initializer in initializers}
    inputs = _values(
        (
            value_info
            for value_info in graph.input
            if value_info.name not in initializer_names
        ),
        dim_param_by_name=dim_param_by_name,
    )
    outputs = _values(graph.output, dim_param_by_name=dim_param_by_name)
    values = _values(
        value_info
        for value_info in graph.value_info
        if value_info.name not in initializer_names | input_names | output_names
    )
    return Graph(
        inputs=inputs,
        outputs=outputs,
        nodes=tuple(nodes),
        initializers=initializers,
        values=values,
        opset_imports=opset_imports,
    )
