package sk.ainet.research.kit

import kotlin.math.sqrt

/** The mean and the sample standard deviation of the values of several seeds. */
public data class MeanStd(val mean: Double, val std: Double, val count: Int)

/**
 * Mean and sample standard deviation (divisor `n − 1`). One value has a deviation of 0; an empty
 * collection has no mean and is an error.
 */
public fun Collection<Double>.meanStd(): MeanStd {
    require(isNotEmpty()) { "The mean of no values is not defined" }
    val mean = sum() / size
    if (size == 1) return MeanStd(mean, 0.0, 1)
    val squares = sumOf { (it - mean) * (it - mean) }
    return MeanStd(mean, sqrt(squares / (size - 1)), size)
}
