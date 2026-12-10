package sk.ainet.research.softmaxfix

import sk.ainet.compile.hlo.StableHloConverterFactory
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext
import sk.ainet.research.kit.jvm.Iree
import java.nio.file.Path
import kotlin.reflect.KClass

/**
 * The margin sweep of [E02MarginSweep] on the compiled path: `logSoftmax` is traced, exported to
 * StableHLO by SKaiNET, compiled by IREE for the CPU and run, with the logits in FP32, FP16 and
 * BF16.
 *
 * The compiled module computes in the float type of its tensors from end to end and rounds after
 * every operation, as the reference implementation of the paper does. The CPU backend of SKaiNET
 * computes a narrow float in FP32 and rounds once, so it cannot show the cliff of a narrow type.
 *
 * It needs IREE (`iree-compile` and `iree-run-module` on the `PATH`, or SKaiNET-IREE-tools), and
 * therefore runs only when it is named: `run --args="E04"`.
 *
 * Only the forward pass: SKaiNET does not export a backward pass to StableHLO.
 */
class E04CompiledPath(private val workDirectory: Path) : Experiment {
    override val id: String = ID
    override val title: String = "Margin sweep of log-softmax through StableHLO and IREE, FP32, FP16 and BF16"
    override val mapsTo: String = "Section 2: the precision cliff per float type (bf16 about 5.5, fp32 about 16.6)"

    private class FloatType<T : DType>(val name: String, val dtype: KClass<T>, val element: String)

    private val floatTypes = listOf(
        FloatType("fp32", FP32::class, "f32"),
        FloatType("fp16", FP16::class, "f16"),
        FloatType("bf16", BF16::class, "bf16"),
    )

    override fun run(context: RunContext): List<ResultRecord> {
        val iree = Iree(workDirectory)
        val rows = E02MarginSweep.gaps.size
        val classes = E02MarginSweep.CLASSES
        val logits = E02MarginSweep.logits()
        return floatTypes.map<FloatType<*>, ResultRecord> { type ->
            val function = "e04_log_softmax_${type.name}"
            val module = when (val compilation = iree.tryCompile(function, export(type.dtype, function, rows, classes, logits))) {
                is Iree.Compilation.Compiled -> compilation.module
                // That the compiler refuses the module on this processor is the result.
                is Iree.Compilation.Refused -> return@map ResultRecord(
                    experiment = id,
                    case = "log_softmax_largest_entry",
                    target = TARGET,
                    floatType = type.name,
                    values = mapOf(
                        "gaps" to E02MarginSweep.gaps,
                        "compilerErrors" to compilation.errors,
                        "ireeVersion" to iree.version,
                    ),
                )
            }
            val output = iree.run(module, function, "${rows}x${classes}x${type.element}=" + logits.joinToString(",") { plain(it) })
            check(output.size == rows * classes) { "$function returned ${output.size} values, expected ${rows * classes}" }
            ResultRecord(
                experiment = id,
                case = "log_softmax_largest_entry",
                target = TARGET,
                floatType = type.name,
                values = mapOf(
                    "gaps" to E02MarginSweep.gaps,
                    "measured" to DoubleArray(rows) { output[it * classes] },
                    "ireeVersion" to iree.version,
                ),
            )
        } + logitSize(iree)
    }

    /**
     * The rows of [E13LogitSize] through the compiled module, in FP32: the same margins with an
     * offset added to every logit.
     */
    private fun logitSize(iree: Iree): ResultRecord {
        val rows = E13LogitSize.rows
        val classes = E13LogitSize.CLASSES
        val logits = E13LogitSize.logits()
        val function = "e04_log_softmax_logit_size_fp32"
        val module = iree.compile(function, export(FP32::class, function, rows, classes, logits))
        val output = iree.run(module, function, "${rows}x${classes}xf32=" + logits.joinToString(",") { plain(it) })
        check(output.size == rows * classes) { "$function returned ${output.size} values, expected ${rows * classes}" }
        return ResultRecord(
            experiment = id,
            case = "log_softmax_largest_entry_by_logit_size",
            target = TARGET,
            floatType = "fp32",
            values = mapOf(
                "offsets" to E13LogitSize.rowOffsets,
                "gaps" to E13LogitSize.rowGaps,
                "measured" to DoubleArray(rows) { output[it * classes] },
                "ireeVersion" to iree.version,
            ),
        )
    }

    /** A multiple of 0.25 without an exponent: `0.5`, `-49.75`. */
    private fun plain(value: Float): String = java.math.BigDecimal(value.toDouble()).toPlainString()

    /** Traces `logSoftmax` over the classes of a `[rows, classes]` tensor of [dtype] and exports it. */
    private fun <T : DType> export(dtype: KClass<T>, name: String, rows: Int, classes: Int, logits: FloatArray): String {
        val context = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val x = context.fromFloatArray<T, Float>(shape = Shape(rows, classes), dtype = dtype, data = logits)
        val inputId = context.session.refOf(x as Tensor<*, *>).id
        val (tape, _) = context.record { context.ops.logSoftmax(x, 1) }
        val graph = requireNotNull(tape) { "The context recorded no tape" }
            .toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(inputId))
        return StableHloConverterFactory.createExtended().convert(graph, name).content
    }

    companion object {
        const val ID: String = "E04"

        /** The target names of this experiment start with this: IREE with its CPU backend. */
        const val TARGET_PREFIX: String = "iree-llvm-cpu-"

        /**
         * The target name of a record: IREE with its CPU backend, for the processor of this machine.
         * IREE compiles for the processor it runs on, also in its container, and the same module
         * can compile on one processor and not on another.
         */
        val TARGET: String = TARGET_PREFIX + architecture(System.getProperty("os.arch"))

        /** The name of a processor architecture as LLVM writes it: `aarch64`, `x86_64`. */
        fun architecture(osArch: String): String = when (osArch.lowercase()) {
            "aarch64", "arm64" -> "aarch64"
            "amd64", "x86_64", "x86-64" -> "x86_64"
            else -> osArch.lowercase()
        }
    }
}
