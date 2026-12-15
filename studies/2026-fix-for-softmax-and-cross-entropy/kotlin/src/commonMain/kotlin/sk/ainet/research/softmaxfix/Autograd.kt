package sk.ainet.research.softmaxfix

import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.trace.GraphSink
import sk.ainet.lang.types.FP32
import sk.ainet.research.kit.bits

/** A recording execution context on the CPU backend: operations are run and written to a gradient tape. */
internal fun recordingContext(): DefaultGraphExecutionContext {
    val dataFactory = DenseTensorDataFactory()
    val graph = DefaultComputeGraph()
    return DefaultGraphExecutionContext(
        baseOps = DefaultCpuOps(dataFactory),
        phase = Phase.TRAIN,
        tensorDataFactory = dataFactory,
        createTapeFactory = { _ -> DefaultGradientTape(true) },
        computeGraph = graph,
        baseSink = GraphSink(graph),
    )
}

internal fun Tensor<*, *>.floats(): FloatArray = data.copyToFloatArray()

/**
 * What [differentiate] computed: [result], the values the function returned; [value], their sum;
 * [gradient], the gradient of the sum with respect to the input.
 */
internal class ValueAndGradient(val value: FloatArray, val gradient: FloatArray, val result: FloatArray)

/**
 * Runs [function] on logits of [shape] in FP32, and differentiates the sum of its result with
 * respect to the logits.
 */
internal fun differentiate(
    shape: Shape,
    logits: FloatArray,
    function: DefaultGraphExecutionContext.(Tensor<FP32, Float>) -> Tensor<FP32, Float>,
): ValueAndGradient {
    val context = recordingContext()
    val x = context.fromFloatArray<FP32, Float>(shape, FP32::class, logits.copyOf()).withRequiresGrad()
    var output: Tensor<FP32, Float>? = null
    val (tape, result) = context.record {
        val y = context.function(x)
        output = y
        y.ops.sum(y, null)
    }
    val value = result.floats()
    (tape as DefaultGradientTape).computeGradients(targets = listOf(result), sources = listOf(x))
    val gradient = requireNotNull(x.grad) { "The tape gave the logits no gradient" }.floats()
    return ValueAndGradient(value, gradient, requireNotNull(output).floats())
}

/** [differentiate] for one row of logits, `[1, C]`. */
internal fun differentiate(
    logits: FloatArray,
    function: DefaultGraphExecutionContext.(Tensor<FP32, Float>) -> Tensor<FP32, Float>,
): ValueAndGradient = differentiate(Shape(1, logits.size), logits, function)

/** The fields of a record for measured float32 values: the values, and their bit patterns, which are exact. */
internal fun measured(values: FloatArray, name: String = "measured"): Map<String, Any?> =
    mapOf(name to values, name + "Bits" to values.bits())
