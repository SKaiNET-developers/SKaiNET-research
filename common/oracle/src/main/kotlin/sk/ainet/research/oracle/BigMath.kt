package sk.ainet.research.oracle

import java.math.BigDecimal
import java.math.MathContext
import java.math.RoundingMode

/**
 * Exponential and logarithm on [BigDecimal], to [DIGITS] significant digits. It is the reference
 * a float computation is compared with, so it uses no floating point of its own: an input that is
 * a `Float` or `Double` is converted exactly, and every step is decimal arithmetic.
 *
 * It is written for the arguments a study of softmax needs (magnitudes up to a few hundred), not
 * as a general library.
 */
public object BigMath {

    /** Significant digits of every result. A float32 result has about 7, a float64 result about 16. */
    public const val DIGITS: Int = 50

    /** The working precision: guard digits beyond [DIGITS] for the series and the reductions. */
    private val work = MathContext(DIGITS + 20, RoundingMode.HALF_EVEN)
    private val out = MathContext(DIGITS, RoundingMode.HALF_EVEN)
    private val two = BigDecimal(2)

    /** The exact decimal value of a double. */
    public fun exact(value: Double): BigDecimal {
        require(value.isFinite()) { "The oracle has no infinite or undefined numbers, got $value" }
        return BigDecimal(value)
    }

    /** The exact decimal value of a float. */
    public fun exact(value: Float): BigDecimal = exact(value.toDouble())

    /** e^x. The argument is halved until it is below 1/8, the series is summed, and the result squared back. */
    public fun exp(x: BigDecimal): BigDecimal = expWork(x).round(out)

    /** ln(x) for x > 0, by Newton's iteration on e^y = x. */
    public fun ln(x: BigDecimal): BigDecimal = lnWork(x).round(out)

    /** e^x − 1 without the loss of digits for a small x: the series without its first term. */
    public fun expm1(x: BigDecimal): BigDecimal {
        if (x.abs() >= BigDecimal("0.5")) return expWork(x).subtract(BigDecimal.ONE, work).round(out)
        var term = x
        var sum = x
        var n = 2
        while (true) {
            term = term.multiply(x, work).divide(BigDecimal(n), work)
            if (term.signum() == 0 || term.abs() < sum.abs().scaleByPowerOfTen(-(DIGITS + 15))) break
            sum = sum.add(term, work)
            n++
        }
        return sum.round(out)
    }

    /** ln(1 + x) for x > −1 without the loss of digits for a small x. */
    public fun log1p(x: BigDecimal): BigDecimal {
        require(x > BigDecimal.ONE.negate()) { "log1p needs an argument above -1, got $x" }
        if (x.abs() >= BigDecimal("0.5")) return lnWork(BigDecimal.ONE.add(x, work)).round(out)
        // ln(1 + x) = 2 artanh(x / (2 + x)) = 2 (t + t³/3 + t⁵/5 + …), t = x / (2 + x)
        val t = x.divide(two.add(x, work), work)
        val t2 = t.multiply(t, work)
        var power = t
        var sum = t
        var n = 3
        while (true) {
            power = power.multiply(t2, work)
            val term = power.divide(BigDecimal(n), work)
            if (term.signum() == 0 || term.abs() < sum.abs().scaleByPowerOfTen(-(DIGITS + 15))) break
            sum = sum.add(term, work)
            n += 2
        }
        return sum.multiply(two, work).round(out)
    }

    private fun expWork(x: BigDecimal): BigDecimal {
        if (x.signum() == 0) return BigDecimal.ONE
        var reduced = x
        var halvings = 0
        while (reduced.abs() > BigDecimal("0.125")) {
            reduced = reduced.divide(two, work)
            halvings++
        }
        // The squarings below double the relative error each time: carry that many extra digits.
        val series = MathContext(work.precision + halvings / 3 + 5, RoundingMode.HALF_EVEN)
        var term = BigDecimal.ONE
        var sum = BigDecimal.ONE
        var n = 1
        while (true) {
            term = term.multiply(reduced, series).divide(BigDecimal(n), series)
            if (term.signum() == 0 || term.abs() < BigDecimal.ONE.scaleByPowerOfTen(-(series.precision + 2))) break
            sum = sum.add(term, series)
            n++
        }
        repeat(halvings) { sum = sum.multiply(sum, series) }
        return sum.round(work)
    }

    private fun lnWork(x: BigDecimal): BigDecimal {
        require(x.signum() > 0) { "ln needs an argument above 0, got $x" }
        if (x.compareTo(BigDecimal.ONE) == 0) return BigDecimal.ZERO
        // A double gives 15 digits to start from; each Newton step doubles them.
        var y = BigDecimal(kotlin.math.ln(x.toDouble()).takeIf { it.isFinite() } ?: (x.precision() - x.scale()) * 2.302585092994046)
        repeat(8) {
            val e = expWork(y)
            // y ← y + 2 (x − e) / (x + e)
            y = y.add(two.multiply(x.subtract(e, work), work).divide(x.add(e, work), work), work)
        }
        return y
    }
}
