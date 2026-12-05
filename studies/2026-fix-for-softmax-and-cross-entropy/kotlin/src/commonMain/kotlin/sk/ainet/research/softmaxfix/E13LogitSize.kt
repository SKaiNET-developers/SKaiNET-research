package sk.ainet.research.softmaxfix

import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext

/**
 * Does the cliff depend on the size of the logits?
 *
 * Softmax does not change when the same number is added to every logit. This experiment adds an
 * offset `c` to the rows of the margin sweep: `(c + g/2, c − g/2, c − g/2)` with target 0, for
 * offsets 0, 1, 2, 4, …, 1024 and gaps `g` from 1 to 40 in steps of 0.5. The margin is
 * `g − ln 2` for every offset, and the largest logit is `c + g/2`.
 *
 * A computation that subtracts the largest logit first has the same cliff for every offset. One
 * that adds the small logarithm to the largest logit before it subtracts loses it at the
 * rounding of that logit, earlier the larger the offset is.
 *
 * Every logit is a multiple of 0.25 below 2048 and exact in float32.
 */
object E13LogitSize : Experiment {
    override val id: String = "E13"
    override val title: String = "The cliff against the size of the logits, FP32"
    override val mapsTo: String = "Section 2 (the cliff is given as a property of the margin); hypothesis H9"

    const val CLASSES: Int = 3

    /** The offsets `c` added to every logit of a row. */
    val offsets: FloatArray = floatArrayOf(0f, 1f, 2f, 4f, 8f, 16f, 32f, 64f, 128f, 256f, 512f, 1024f)

    /** The gaps `g`: 1, 1.5, …, 40. */
    val gaps: FloatArray = FloatArray(79) { 1f + 0.5f * it }

    val rows: Int get() = offsets.size * gaps.size

    /** The offset and the gap of every row, in the order of the rows: all gaps of the first offset, then the next. */
    val rowOffsets: FloatArray get() = FloatArray(rows) { offsets[it / gaps.size] }
    val rowGaps: FloatArray get() = FloatArray(rows) { gaps[it % gaps.size] }

    /** The logits of all rows, `[rows, 3]`, row-major. */
    fun logits(): FloatArray {
        val c = rowOffsets
        val g = rowGaps
        return FloatArray(rows * CLASSES) { i ->
            val row = i / CLASSES
            if (i % CLASSES == 0) c[row] + g[row] / 2 else c[row] - g[row] / 2
        }
    }

    override fun run(context: RunContext): List<ResultRecord> {
        val shape = Shape(rows, CLASSES)
        fun column(values: FloatArray, k: Int) = FloatArray(rows) { values[it * CLASSES + k] }
        fun record(case: String, values: Map<String, Any?>) = ResultRecord(
            experiment = id, case = case, target = context.target, floatType = "fp32",
            values = mapOf("offsets" to rowOffsets, "gaps" to rowGaps) + values,
        )

        val forward = recordingContext()
        val z = forward.fromFloatArray<FP32, Float>(shape, FP32::class, logits())
        val logSoftmax = z.ops.logSoftmax(z, 1).floats()

        val crossEntropy = differentiate(shape, logits()) { x ->
            val targets = fromIntArray<Int32, Int>(Shape(rows), Int32::class, IntArray(rows))
            CrossEntropyLoss().forward(x, targets, this, Reduction.SUM)
        }
        return listOf(
            record("log_softmax_largest_entry", measured(column(logSoftmax, 0))),
            record("cross_entropy_gradient_at_target", measured(column(crossEntropy.gradient, 0))),
        )
    }
}
