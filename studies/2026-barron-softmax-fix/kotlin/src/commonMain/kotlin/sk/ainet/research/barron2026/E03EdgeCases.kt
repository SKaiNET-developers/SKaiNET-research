package sk.ainet.research.barron2026

import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext
import sk.ainet.research.kit.bits

/**
 * Inputs at the edges of the worked examples.
 *
 * - Two equal largest logits: the fixed form of log-softmax takes the largest logit out of the
 *   sum, and there are two of them.
 * - Logits of minus infinity. Version 3 of the paper has an erratum about them: an earlier
 *   listing returned a gradient that is not a number when all but one logit is `−inf`. A class
 *   at `−inf` has the probability 0 and takes no part.
 * - The worked example with the classes along dimension 0, which takes another path through a
 *   kernel than the last dimension.
 */
object E03EdgeCases : Experiment {
    override val id: String = "E03"
    override val title: String = "Edge cases: equal largest logits, logits of minus infinity, another class dimension"
    override val mapsTo: String = "Section 2 and the erratum of version 3"

    private const val NEG = Float.NEGATIVE_INFINITY

    /** name → (logits of one row, target class). */
    val rows: List<Triple<String, FloatArray, Int>> = listOf(
        Triple("two_equal_largest", floatArrayOf(5f, 5f, -20f), 0),
        Triple("two_equal_largest_dominating", floatArrayOf(12f, 12f, -12f), 1),
        Triple("all_but_one_minus_infinity", floatArrayOf(0f, NEG, NEG), 0),
        Triple("one_minus_infinity", floatArrayOf(3f, 1f, NEG), 0),
        Triple("one_minus_infinity_target_is_smaller", floatArrayOf(3f, 1f, NEG), 1),
    )

    override fun run(context: RunContext): List<ResultRecord> {
        fun record(case: String, values: Map<String, Any?>) =
            ResultRecord(experiment = id, case = case, target = context.target, floatType = "fp32", values = values)

        val records = mutableListOf<ResultRecord>()
        for ((name, logits, target) in rows) {
            val forward = recordingContext()
            val z = forward.fromFloatArray<FP32, Float>(Shape(1, logits.size), FP32::class, logits.copyOf())
            val inputs = mapOf("logits" to logits, "logitsBits" to logits.bits(), "targetClass" to target)
            records += record("log_softmax_$name", inputs + measured(z.ops.logSoftmax(z, 1).floats()))

            val crossEntropy = differentiate(logits) { x ->
                val t = fromIntArray<Int32, Int>(Shape(1), Int32::class, intArrayOf(target))
                CrossEntropyLoss().forward(x, t, this, Reduction.SUM)
            }
            records += record("cross_entropy_loss_$name", inputs + measured(crossEntropy.value))
            records += record("cross_entropy_gradient_$name", inputs + measured(crossEntropy.gradient))
        }

        // The first worked example as a column: classes along dimension 0 of [3, 1].
        val column = E01WorkedExamples.collapseLogits
        val forward = recordingContext()
        val z = forward.fromFloatArray<FP32, Float>(Shape(column.size, 1), FP32::class, column.copyOf())
        records += record(
            "log_softmax_classes_on_dimension_0",
            mapOf("logits" to column, "logitsBits" to column.bits(), "targetClass" to 0) + measured(z.ops.logSoftmax(z, 0).floats()),
        )
        return records
    }
}
