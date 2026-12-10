<!-- AUTO-GENERATED FILE. DO NOT EDIT. -->
<!-- Regenerate with: UPDATE_REFS=1 pytest -q tests/test_official_onnx_files_docs.py::test_official_onnx_file_support_doc -->

# Supported operators

Operators are marked supported when they appear in an ONNX file with a successful verify result.

The `Notes` column links to implementation notes in [`docs/operator-notes.md`](docs/operator-notes.md); the `Relevant CLI options` column lists CLI flags that specifically affect the operator's generated code. Both are maintained in [`docs/operator-metadata.json`](docs/operator-metadata.json). The `Range analysis` column says how the unit specification (`--spec-out`) bounds the values the operator computes from the specified ranges of the graph inputs (`interval`: an interval per element, `zonotope`: an affine form of the inputs per element); see [`docs/unit-spec.md`](docs/unit-spec.md#value-ranges). The `Requirement template` column marks the operators whose requirement in the unit specification states their ONNX semantics for the concrete shapes and attributes; the others get the generic requirement (see [`docs/unit-spec.md`](docs/unit-spec.md#output-needs)).

Supported operators: 266 / 266

| Operator | Supported | Notes | Relevant CLI options | Range analysis | Requirement template |
| --- | --- | --- | --- | --- | --- |
| Abs | ✅ |  |  | interval | ✅ |
| Acos | ✅ |  |  | interval |  |
| Acosh | ✅ |  |  | interval |  |
| Add | ✅ |  |  | interval, zonotope | ✅ |
| Affine | ✅ |  |  | interval |  |
| AffineGrid | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| And | ✅ |  |  | interval |  |
| ArgMax | ✅ |  |  | interval |  |
| ArgMin | ✅ |  |  | interval |  |
| Asin | ✅ |  |  | interval |  |
| Asinh | ✅ |  |  | interval, zonotope |  |
| Atan | ✅ |  |  | interval, zonotope |  |
| Atanh | ✅ |  |  | interval |  |
| Attention | ✅ | [Notes](docs/operator-notes.md#attention-and-transformers) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| AveragePool | ✅ |  |  | interval, zonotope | ✅ |
| BatchNormalization | ✅ | [Notes](docs/operator-notes.md#normalization-variants) |  | interval, zonotope |  |
| Bernoulli | ✅ | [Notes](docs/operator-notes.md#random-number-generation-randomuniform-bernoulli) |  |  |  |
| BitCast | ✅ |  |  |  |  |
| BitShift | ✅ |  |  | interval |  |
| BitwiseAnd | ✅ |  |  | interval |  |
| BitwiseNot | ✅ |  |  | interval |  |
| BitwiseOr | ✅ |  |  | interval |  |
| BitwiseXor | ✅ |  |  | interval |  |
| BlackmanWindow | ✅ |  |  |  |  |
| Cast | ✅ |  |  | interval, zonotope |  |
| CastLike | ✅ |  |  | interval |  |
| CausalConvWithState | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` |  |  |
| Ceil | ✅ |  |  | interval | ✅ |
| Celu | ✅ |  |  | interval |  |
| CenterCropPad | ✅ |  |  | interval |  |
| Clip | ✅ |  |  | interval, zonotope |  |
| Col2Im | ✅ | [Notes](docs/operator-notes.md#reconstruction-col2im-maxunpool) |  | interval |  |
| Compress | ✅ | [Notes](docs/operator-notes.md#dynamic-output-operators-unique-nonzero-compress) |  | interval |  |
| Concat | ✅ |  |  | interval, zonotope | ✅ |
| ConcatFromSequence | ✅ |  | `--sequence-element-shape` |  |  |
| Constant | ✅ |  |  |  |  |
| ConstantOfShape | ✅ |  |  | interval |  |
| Conv | ✅ | [Notes](docs/operator-notes.md#convolution-family-conv-convtranspose-deformconv) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval, zonotope | ✅ |
| ConvInteger | ✅ |  |  | interval |  |
| ConvTranspose | ✅ | [Notes](docs/operator-notes.md#convolution-family-conv-convtranspose-deformconv) |  | interval |  |
| Cos | ✅ |  |  | interval | ✅ |
| Cosh | ✅ |  |  | interval |  |
| Crop | ✅ |  |  | interval |  |
| CumProd | ✅ |  |  | interval |  |
| CumSum | ✅ |  |  | interval |  |
| DFT | ✅ | [Notes](docs/operator-notes.md#fft-related-operators-dft-stft) |  |  |  |
| DeformConv | ✅ | [Notes](docs/operator-notes.md#convolution-family-conv-convtranspose-deformconv) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| DepthToSpace | ✅ |  |  | interval, zonotope |  |
| DequantizeLinear | ✅ | [Notes](docs/operator-notes.md#quantization-quantizelinear-dequantizelinear) |  | interval | ✅ |
| Det | ✅ |  |  |  |  |
| Div | ✅ |  |  | interval, zonotope | ✅ |
| Dropout | ✅ |  |  | interval, zonotope |  |
| DynamicQuantizeLinear | ✅ |  |  | interval |  |
| DynamicSlice | ✅ |  |  |  |  |
| Einsum | ✅ | [Notes](docs/operator-notes.md#einsum) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` |  |  |
| Elu | ✅ |  |  | interval |  |
| Equal | ✅ |  |  | interval |  |
| Erf | ✅ |  |  | interval, zonotope | ✅ |
| Exp | ✅ |  |  | interval, zonotope | ✅ |
| Expand | ✅ |  |  | interval, zonotope |  |
| EyeLike | ✅ |  |  | interval |  |
| Flatten | ✅ |  |  | interval, zonotope | ✅ |
| Floor | ✅ |  |  | interval | ✅ |
| GRU | ✅ | [Notes](docs/operator-notes.md#recurrent-networks-lstm-gru-rnn) |  | interval |  |
| Gather | ✅ |  |  | interval, zonotope |  |
| GatherElements | ✅ |  |  | interval, zonotope |  |
| GatherND | ✅ |  |  | interval, zonotope |  |
| Gelu | ✅ |  |  | interval |  |
| Gemm | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval, zonotope | ✅ |
| GlobalAveragePool | ✅ |  |  | interval, zonotope | ✅ |
| GlobalMaxPool | ✅ |  |  | interval | ✅ |
| Greater | ✅ |  |  | interval |  |
| GreaterOrEqual | ✅ |  |  | interval |  |
| GridSample | ✅ | [Notes](docs/operator-notes.md#spatial-sampling-resize-gridsample-roialign) |  | interval |  |
| GroupNormalization | ✅ | [Notes](docs/operator-notes.md#normalization-variants) |  | interval |  |
| HammingWindow | ✅ |  |  |  |  |
| HannWindow | ✅ |  |  |  |  |
| HardSigmoid | ✅ |  |  | interval |  |
| HardSwish | ✅ |  |  | interval |  |
| Hardmax | ✅ |  |  | interval |  |
| Identity | ✅ |  |  | interval, zonotope |  |
| If | ✅ |  |  | interval |  |
| ImageDecoder | ✅ | [Notes](docs/operator-notes.md#image-decoding-imagedecoder) | `--image-decoder-libs` |  |  |
| ImageScaler | ✅ |  |  | interval |  |
| InstanceNormalization | ✅ | [Notes](docs/operator-notes.md#normalization-variants) |  | interval |  |
| IsInf | ✅ |  |  | interval |  |
| IsNaN | ✅ |  |  | interval |  |
| LRN | ✅ |  |  | interval |  |
| LSTM | ✅ | [Notes](docs/operator-notes.md#recurrent-networks-lstm-gru-rnn) |  | interval |  |
| LayerNormalization | ✅ | [Notes](docs/operator-notes.md#normalization-variants) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval, zonotope |  |
| LeakyRelu | ✅ |  |  | interval, zonotope |  |
| Less | ✅ |  |  | interval |  |
| LessOrEqual | ✅ |  |  | interval |  |
| LinearAttention | ✅ |  |  |  |  |
| Log | ✅ |  |  | interval, zonotope | ✅ |
| LogSoftmax | ✅ | [Notes](docs/operator-notes.md#softmax-and-logsoftmax) |  | interval, zonotope | ✅ |
| Loop | ✅ | [Notes](docs/operator-notes.md#control-flow-loop-scan) |  | interval |  |
| LpNormalization | ✅ |  |  | interval |  |
| LpPool | ✅ |  |  | interval | ✅ |
| MatMul | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval, zonotope | ✅ |
| MatMulInteger | ✅ |  |  | interval |  |
| Max | ✅ |  |  | interval, zonotope |  |
| MaxPool | ✅ |  |  | interval | ✅ |
| MaxUnpool | ✅ | [Notes](docs/operator-notes.md#reconstruction-col2im-maxunpool) |  |  |  |
| Mean | ✅ |  |  | interval, zonotope |  |
| MeanVarianceNormalization | ✅ |  |  | interval |  |
| MelWeightMatrix | ✅ | [Notes](docs/operator-notes.md#mel-frequency-filter-banks-melweightmatrix) |  |  |  |
| Min | ✅ |  |  | interval, zonotope |  |
| Mish | ✅ |  |  | interval |  |
| Mod | ✅ |  |  | interval |  |
| Mul | ✅ |  |  | interval, zonotope | ✅ |
| Neg | ✅ |  |  | interval, zonotope | ✅ |
| NegativeLogLikelihoodLoss | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` |  |  |
| NonMaxSuppression | ✅ | [Notes](docs/operator-notes.md#selection-and-filtering-topk-nonmaxsuppression) |  |  |  |
| NonZero | ✅ | [Notes](docs/operator-notes.md#dynamic-output-operators-unique-nonzero-compress) |  |  |  |
| Not | ✅ |  |  | interval |  |
| OneHot | ✅ |  |  | interval |  |
| OptionalGetElement | ✅ |  |  |  |  |
| OptionalHasElement | ✅ |  |  |  |  |
| Or | ✅ |  |  | interval |  |
| PRelu | ✅ |  |  | interval |  |
| Pad | ✅ |  |  | interval, zonotope |  |
| Pow | ✅ |  |  | interval, zonotope |  |
| QLinearConv | ✅ |  |  | interval |  |
| QLinearMatMul | ✅ |  |  | interval |  |
| QuantizeLinear | ✅ | [Notes](docs/operator-notes.md#quantization-quantizelinear-dequantizelinear) |  | interval | ✅ |
| RMSNormalization | ✅ | [Notes](docs/operator-notes.md#normalization-variants) |  | interval |  |
| RNN | ✅ | [Notes](docs/operator-notes.md#recurrent-networks-lstm-gru-rnn) |  | interval |  |
| RandomUniformLike | ✅ | [Notes](docs/operator-notes.md#random-number-generation-randomuniform-bernoulli) |  |  |  |
| Range | ✅ |  |  | interval |  |
| Reciprocal | ✅ |  |  | interval | ✅ |
| ReduceL1 | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval | ✅ |
| ReduceL2 | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval | ✅ |
| ReduceLogSum | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval | ✅ |
| ReduceLogSumExp | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval | ✅ |
| ReduceMax | ✅ |  |  | interval | ✅ |
| ReduceMean | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval, zonotope | ✅ |
| ReduceMin | ✅ |  |  | interval | ✅ |
| ReduceProd | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval | ✅ |
| ReduceSum | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval, zonotope | ✅ |
| ReduceSumSquare | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval | ✅ |
| RegexFullMatch | ✅ |  |  |  |  |
| Relu | ✅ |  |  | interval, zonotope | ✅ |
| Reshape | ✅ |  |  | interval, zonotope | ✅ |
| Resize | ✅ | [Notes](docs/operator-notes.md#spatial-sampling-resize-gridsample-roialign) |  | interval |  |
| ReverseSequence | ✅ |  |  | interval |  |
| RoiAlign | ✅ | [Notes](docs/operator-notes.md#spatial-sampling-resize-gridsample-roialign) |  | interval |  |
| RotaryEmbedding | ✅ | [Notes](docs/operator-notes.md#attention-and-transformers) |  | interval |  |
| Round | ✅ |  |  | interval |  |
| STFT | ✅ | [Notes](docs/operator-notes.md#fft-related-operators-dft-stft) |  |  |  |
| Scale | ✅ |  |  | interval |  |
| Scan | ✅ | [Notes](docs/operator-notes.md#control-flow-loop-scan) |  | interval |  |
| Scatter | ✅ |  |  | interval |  |
| ScatterElements | ✅ |  |  | interval |  |
| ScatterND | ✅ |  |  | interval |  |
| Selu | ✅ |  |  | interval |  |
| SequenceAt | ✅ |  | `--sequence-element-shape` |  |  |
| SequenceConstruct | ✅ |  | `--sequence-element-shape` |  |  |
| SequenceEmpty | ✅ |  | `--sequence-element-shape` |  |  |
| SequenceErase | ✅ |  | `--sequence-element-shape` |  |  |
| SequenceInsert | ✅ |  | `--sequence-element-shape` |  |  |
| SequenceLength | ✅ |  | `--sequence-element-shape` |  |  |
| SequenceMap | ✅ |  | `--sequence-element-shape` |  |  |
| Shape | ✅ |  |  | interval |  |
| Shrink | ✅ |  |  | interval |  |
| Sigmoid | ✅ |  |  | interval, zonotope | ✅ |
| Sign | ✅ |  |  | interval |  |
| Sin | ✅ |  |  | interval | ✅ |
| Sinh | ✅ |  |  | interval, zonotope |  |
| Size | ✅ |  |  | interval |  |
| Slice | ✅ |  |  | interval, zonotope |  |
| Softmax | ✅ | [Notes](docs/operator-notes.md#softmax-and-logsoftmax) |  | interval, zonotope | ✅ |
| SoftmaxCrossEntropyLoss | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` |  |  |
| Softplus | ✅ |  |  | interval, zonotope |  |
| Softsign | ✅ |  |  | interval, zonotope |  |
| SpaceToDepth | ✅ |  |  | interval, zonotope |  |
| Split | ✅ |  |  | interval, zonotope |  |
| SplitToSequence | ✅ |  | `--sequence-element-shape` |  |  |
| Sqrt | ✅ |  |  | interval, zonotope | ✅ |
| Squeeze | ✅ |  |  | interval, zonotope | ✅ |
| StringConcat | ✅ |  |  |  |  |
| StringNormalizer | ✅ |  |  |  |  |
| StringSplit | ✅ |  |  |  |  |
| Sub | ✅ |  |  | interval, zonotope | ✅ |
| Sum | ✅ |  |  | interval, zonotope |  |
| SwiGLU | ✅ |  |  | interval |  |
| Swish | ✅ |  |  | interval |  |
| Tan | ✅ |  |  | interval |  |
| Tanh | ✅ |  |  | interval, zonotope | ✅ |
| TensorScatter | ✅ |  |  | interval |  |
| TfIdfVectorizer | ✅ | [Notes](docs/operator-notes.md#text-processing-tfidfvectorizer-labelencoder) |  |  |  |
| ThresholdedRelu | ✅ |  |  | interval |  |
| Tile | ✅ |  |  | interval, zonotope |  |
| TopK | ✅ | [Notes](docs/operator-notes.md#selection-and-filtering-topk-nonmaxsuppression) |  | interval |  |
| Transpose | ✅ |  |  | interval, zonotope | ✅ |
| Trilu | ✅ |  |  | interval |  |
| Unique | ✅ | [Notes](docs/operator-notes.md#dynamic-output-operators-unique-nonzero-compress) |  |  |  |
| Unsqueeze | ✅ |  |  | interval, zonotope | ✅ |
| Upsample | ✅ |  |  | interval |  |
| Where | ✅ |  |  | interval, zonotope |  |
| Xor | ✅ |  |  | interval |  |
| ai.onnx.ml.ArrayFeatureExtractor | ✅ |  |  |  |  |
| ai.onnx.ml.Binarizer | ✅ |  |  |  |  |
| ai.onnx.ml.LabelEncoder | ✅ | [Notes](docs/operator-notes.md#text-processing-tfidfvectorizer-labelencoder) |  |  |  |
| ai.onnx.ml.TreeEnsemble | ✅ | [Notes](docs/operator-notes.md#tree-based-models-treeensemble-treeensembleclassifier) |  |  |  |
| ai.onnx.preview.FlexAttention | ✅ |  |  |  |  |
| ai.onnx.preview.training.Adagrad | ✅ |  |  |  |  |
| ai.onnx.preview.training.Adam | ✅ |  |  |  |  |
| ai.onnx.preview.training.Gradient | ✅ |  |  |  |  |
| ai.onnx.preview.training.Momentum | ✅ |  |  |  |  |
| com.microsoft.Attention | ✅ | [Notes](docs/operator-notes.md#attention-and-transformers) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.AttnLSTM | ✅ |  |  |  |  |
| com.microsoft.BiasGelu | ✅ |  |  | interval |  |
| com.microsoft.BifurcationDetector | ✅ |  |  |  |  |
| com.microsoft.CDist | ✅ |  |  |  |  |
| com.microsoft.CausalConvWithState | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` |  |  |
| com.microsoft.ConvTransposeWithDynamicPads | ✅ |  |  |  |  |
| com.microsoft.CropAndResize | ✅ |  |  | interval |  |
| com.microsoft.DecoderMaskedMultiHeadAttention | ✅ |  |  |  |  |
| com.microsoft.DequantizeLinear | ✅ | [Notes](docs/operator-notes.md#quantization-quantizelinear-dequantizelinear) |  | interval | ✅ |
| com.microsoft.DynamicQuantizeLSTM | ✅ |  |  |  |  |
| com.microsoft.DynamicQuantizeMatMul | ✅ |  |  | interval |  |
| com.microsoft.DynamicTimeWarping | ✅ |  |  |  |  |
| com.microsoft.EmbedLayerNormalization | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.ExpandDims | ✅ |  |  | interval |  |
| com.microsoft.FastGelu | ✅ |  |  | interval |  |
| com.microsoft.FusedConv | ✅ | [Notes](docs/operator-notes.md#convolution-family-conv-convtranspose-deformconv) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.FusedMatMul | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.GatherBlockQuantized | ✅ |  |  | interval |  |
| com.microsoft.GridSample | ✅ | [Notes](docs/operator-notes.md#spatial-sampling-resize-gridsample-roialign) |  | interval |  |
| com.microsoft.GroupQueryAttention | ✅ | [Notes](docs/operator-notes.md#attention-and-transformers) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.Inverse | ✅ |  |  |  |  |
| com.microsoft.LinearAttention | ✅ |  |  |  |  |
| com.microsoft.MatMulBnb4 | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` |  |  |
| com.microsoft.MatMulInteger16 | ✅ |  |  | interval |  |
| com.microsoft.MatMulIntegerToFloat | ✅ |  |  | interval |  |
| com.microsoft.MatMulNBits | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.MaxpoolWithMask | ✅ |  |  | interval |  |
| com.microsoft.MoE | ✅ |  |  |  |  |
| com.microsoft.MultiHeadAttention | ✅ | [Notes](docs/operator-notes.md#attention-and-transformers) | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.MurmurHash3 | ✅ |  |  |  |  |
| com.microsoft.NGramRepeatBlock | ✅ |  |  |  |  |
| com.microsoft.NhwcMaxPool | ✅ |  |  | interval |  |
| com.microsoft.QAttention | ✅ |  |  | interval |  |
| com.microsoft.QEmbedLayerNormalization | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.QGemm | ✅ |  |  | interval |  |
| com.microsoft.QLinearAdd | ✅ |  |  | interval |  |
| com.microsoft.QLinearAveragePool | ✅ |  |  | interval |  |
| com.microsoft.QLinearConcat | ✅ |  |  | interval |  |
| com.microsoft.QLinearGlobalAveragePool | ✅ |  |  | interval |  |
| com.microsoft.QLinearLeakyRelu | ✅ |  |  | interval |  |
| com.microsoft.QLinearMul | ✅ |  |  | interval |  |
| com.microsoft.QLinearSigmoid | ✅ |  |  | interval |  |
| com.microsoft.QLinearSoftmax | ✅ | [Notes](docs/operator-notes.md#softmax-and-logsoftmax) | `--replicate-ort-bugs` | interval |  |
| com.microsoft.QLinearWhere | ✅ |  |  | interval |  |
| com.microsoft.QMoE | ✅ |  |  |  |  |
| com.microsoft.QuantizeLinear | ✅ | [Notes](docs/operator-notes.md#quantization-quantizelinear-dequantizelinear) |  | interval | ✅ |
| com.microsoft.RotaryEmbedding | ✅ | [Notes](docs/operator-notes.md#attention-and-transformers) |  | interval |  |
| com.microsoft.SampleOp | ✅ |  |  |  |  |
| com.microsoft.SkipLayerNormalization | ✅ |  | `--fp32-accumulation-strategy`, `--fp16-accumulation-strategy` | interval |  |
| com.microsoft.SparseToDenseMatMul | ✅ |  |  |  |  |
| com.microsoft.Tokenizer | ✅ |  |  |  |  |
| com.microsoft.Trilu | ✅ |  |  | interval |  |
| com.microsoft.UnfoldTensor | ✅ |  |  |  |  |
| com.microsoft.Unique | ✅ | [Notes](docs/operator-notes.md#dynamic-output-operators-unique-nonzero-compress) |  |  |  |
| com.microsoft.WordConvEmbedding | ✅ |  |  |  |  |
