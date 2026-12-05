package sk.ainet.research.barron2026

import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext

/**
 * A sweep of the margin: where does the gradient at the target become zero?
 *
 * One row of logits per margin, `(g/2, −g/2, −g/2)` with target 0, for a gap `g` from 1 to 100
 * in steps of 0.5. The margin of the paper is `m = g − ln 2`. Every logit is a multiple of 0.25
 * and exact in float32.
 *
 * The paper gives the margin at which the standard computation fails as about 16.6 in fp32, and
 * says the fixed forms hold down to the underflow of `exp(−m)`, about 88.
 *
 * Three quantities per margin:
 * - `log_softmax_largest_entry`: `logSoftmax(z)[0]`; the reference is `−log1p(2 e^{−g})`.
 * - `cross_entropy_gradient`: the gradient of the cross-entropy at the target, and at one other
 *   class; the reference at the target is minus twice the other.
 * - `softmax_gradient`: the gradient of `softmax(z)[0]` at its own logit, and at another.
 */
object E02MarginSweep : Experiment {
    override val id: String = "E02"
    override val title: String = "Margin sweep: where the gradient at the target is lost, FP32"
    override val mapsTo: String = "Section 2: the precision cliff (about 16.6 in fp32) and the range of the fixed forms"

    const val CLASSES: Int = 3

    /** The gaps `g`: 1, 1.5, …, 100. */
    val gaps: FloatArray = FloatArray(199) { 1f + 0.5f * it }

    /** The logits of all rows, `[gaps.size, 3]`, row-major. */
    fun logits(): FloatArray = FloatArray(gaps.size * CLASSES) { i ->
        val half = gaps[i / CLASSES] / 2
        if (i % CLASSES == 0) half else -half
    }

    override fun run(context: RunContext): List<ResultRecord> {
        val rows = gaps.size
        val shape = Shape(rows, CLASSES)
        fun column(values: FloatArray, k: Int) = FloatArray(rows) { values[it * CLASSES + k] }
        fun record(case: String, values: Map<String, Any?>) = ResultRecord(
            experiment = id, case = case, target = context.target, floatType = "fp32", values = mapOf("gaps" to gaps) + values,
        )

        val forward = recordingContext()
        val z = forward.fromFloatArray<FP32, Float>(shape, FP32::class, logits())
        val logSoftmax = z.ops.logSoftmax(z, 1).floats()

        // The sum of the losses of all rows: the gradient of a row is the gradient of its own loss.
        val crossEntropy = differentiate(shape, logits()) { x ->
            val targets = fromIntArray<Int32, Int>(Shape(rows), Int32::class, IntArray(rows))
            CrossEntropyLoss().forward(x, targets, this, Reduction.SUM)
        }
        // The sum of softmax(z)[0] over the rows.
        val softmax = differentiate(shape, logits()) { x ->
            val q = x.ops.softmax(x, 1)
            val first = fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(rows * CLASSES) { if (it % CLASSES == 0) 1f else 0f })
            q.ops.multiply(q, first)
        }

        return listOf(
            record("log_softmax_largest_entry", measured(column(logSoftmax, 0))),
            record(
                "cross_entropy_gradient",
                measured(column(crossEntropy.gradient, 0), "atTarget") + measured(column(crossEntropy.gradient, 1), "atOther"),
            ),
            record(
                "softmax_gradient",
                measured(column(softmax.gradient, 0), "atTarget") + measured(column(softmax.gradient, 1), "atOther"),
            ),
        )
    }
}
