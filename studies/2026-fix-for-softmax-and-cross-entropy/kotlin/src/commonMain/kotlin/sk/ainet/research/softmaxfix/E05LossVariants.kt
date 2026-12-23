package sk.ainet.research.softmaxfix

import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.Int32
import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext

/**
 * The loss variants of the comparison in Section 6 of the paper ([LossVariant]), each over the
 * margin sweep of [E02MarginSweep], in FP32: the value of the loss of every row, and its gradient
 * at the target and at another class.
 *
 * This is the check that each variant computes what its definition says before it trains a model
 * (E06): the JVM runner compares every number with the reference.
 */
object E05LossVariants : Experiment {
    override val id: String = "E05"
    override val title: String = "The loss variants of the comparison over the margin sweep, FP32"
    override val mapsTo: String = "Section 6: the methods of Table 1"

    override fun run(context: RunContext): List<ResultRecord> {
        val rows = E02MarginSweep.gaps.size
        val classes = E02MarginSweep.CLASSES
        val shape = Shape(rows, classes)
        fun column(values: FloatArray, k: Int) = FloatArray(rows) { values[it * classes + k] }
        fun record(case: String, values: Map<String, Any?>) = ResultRecord(
            experiment = id, case = case, target = context.target, floatType = "fp32",
            values = mapOf("gaps" to E02MarginSweep.gaps) + values,
        )
        return LossVariant.all.flatMap { variant ->
            val loss = differentiate(shape, E02MarginSweep.logits()) { x ->
                val targets = fromIntArray<Int32, Int>(Shape(rows), Int32::class, IntArray(rows))
                variant.forward(x, targets, this, Reduction.NONE)
            }
            listOf(
                record("${variant.id}_loss", measured(loss.result)),
                record(
                    "${variant.id}_gradient",
                    measured(column(loss.gradient, 0), "atTarget") + measured(column(loss.gradient, 1), "atOther"),
                ),
            )
        }
    }
}
