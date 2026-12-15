package sk.ainet.research.oracle

import java.math.BigDecimal
import java.math.MathContext
import kotlin.test.Test
import kotlin.test.assertTrue

/** The oracle against numbers that are known in closed form, and against the worked examples of arXiv:2610.31642. */
class SoftmaxOracleTest {

    private fun row(vararg values: Float): List<BigDecimal> = values.map { BigMath.exact(it) }

    private fun assertClose(expected: BigDecimal, actual: BigDecimal, digits: Int, what: String) {
        val error = expected.subtract(actual).abs()
        assertTrue(error <= expected.abs().scaleByPowerOfTen(-digits), "$what: expected $expected, got $actual")
    }

    private fun assertFloatDigits(expected: String, actual: BigDecimal, what: String) {
        // The paper prints four significant digits.
        val want = BigDecimal(expected)
        assertTrue(want.subtract(actual).abs() <= want.abs().scaleByPowerOfTen(-3), "$what: expected $expected, got $actual")
    }

    @Test
    fun the_worked_example_of_softmax_collapse() {
        val z = row(9f, -9f, -9f)
        // Closed form: log q_0 = −log1p(2 e^−18).
        val closed = BigMath.log1p(BigDecimal(2).multiply(BigMath.exp(BigDecimal(-18)))).negate()
        val logQ = SoftmaxOracle.logSoftmax(z)
        assertClose(closed, logQ[0], 45, "log softmax at the largest entry")
        assertFloatDigits("-3.046e-8", logQ[0], "log softmax, paper")

        val gradient = SoftmaxOracle.crossEntropyGradient(z, target = 0)
        assertFloatDigits("-3.046e-8", gradient[0], "gradient at the target, paper")
        assertFloatDigits("1.523e-8", gradient[1], "gradient at another class, paper")
        val sum = gradient.fold(BigDecimal.ZERO, BigDecimal::add)
        assertTrue(sum.abs() < BigDecimal("1e-55"), "the gradients sum to zero, got $sum")

        assertFloatDigits("3.046e-8", SoftmaxOracle.crossEntropy(z, 0), "loss, paper")
        // The margin: 18 − ln 2.
        assertClose(BigDecimal(18).subtract(BigMath.ln(BigDecimal(2))), SoftmaxOracle.margin(z, 0), 45, "margin")

        val softmaxGradient = SoftmaxOracle.softmaxGradient(z, listOf(BigDecimal.ONE, BigDecimal.ZERO, BigDecimal.ZERO))
        assertFloatDigits("3.046e-8", softmaxGradient[0], "gradient of softmax[0], paper")
        assertFloatDigits("-1.523e-8", softmaxGradient[1], "gradient of softmax[0] at another class, paper")
    }

    @Test
    fun the_worked_example_of_softmax_cancellation() {
        // The float32 inputs of the paper: teacher (2, 1, 0), student = teacher + (−1e-7, 1e-7, 0) in float32.
        val teacher = row(2f, 1f, 0f)
        val student = row(2f - 1e-7f, 1f + 1e-7f, 0f)
        val (value, gradient) = SoftmaxOracle.distillation(student, teacher, BigDecimal.ONE)
        assertFloatDigits("-4.596e-8", gradient[0], "gradient 0, paper")
        assertFloatDigits("4.144e-8", gradient[1], "gradient 1, paper")
        assertFloatDigits("4.513e-9", gradient[2], "gradient 2, paper")
        assertTrue(value.signum() > 0 && value < BigDecimal("1e-13"), "a divergence is above zero and tiny here, got $value")
    }

    @Test
    fun equal_logits_have_no_divergence_and_no_gradient() {
        val z = row(2f, 1f, 0f, -3.5f)
        val (value, gradient) = SoftmaxOracle.distillation(z, z, BigDecimal(4))
        assertTrue(value.signum() == 0, "value $value")
        assertTrue(gradient.all { it.signum() == 0 }, "gradient $gradient")
    }

    @Test
    fun the_temperature_scales_value_and_gradient() {
        // Two classes, teacher (0, 0): p = (1/2, 1/2). Student (a, −a) at T: q_0 = 1 / (1 + e^{−2a/T}).
        val a = BigDecimal("0.75")
        val t = BigDecimal(4)
        val mc = MathContext(60)
        val q0 = BigDecimal.ONE.divide(BigDecimal.ONE.add(BigMath.exp(a.multiply(BigDecimal(-2)).divide(t, mc))), mc)
        val (value, gradient) = SoftmaxOracle.distillation(listOf(a, a.negate()), listOf(BigDecimal.ZERO, BigDecimal.ZERO), t)
        assertClose(t.multiply(q0.subtract(BigDecimal("0.5"))), gradient[0], 44, "gradient")
        // KL = −½ ln(4 q_0 (1 − q_0)).
        val kl = BigMath.ln(BigDecimal(4).multiply(q0).multiply(BigDecimal.ONE.subtract(q0))).divide(BigDecimal(-2), mc)
        assertClose(t.multiply(t).multiply(kl), value, 44, "value")
    }

    @Test
    fun softmax_of_equal_logits_is_uniform() {
        val q = SoftmaxOracle.softmax(row(3f, 3f, 3f, 3f))
        q.forEach { assertClose(BigDecimal("0.25"), it, 45, "uniform") }
    }

    @Test
    fun stableMax_cross_entropy_by_hand() {
        // s(2) = 3, s(0) = 1, s(-1) = 1/2; the sum is 9/2.
        val (value, gradient) = SoftmaxOracle.stableMaxCrossEntropy(row(2f, 0f, -1f), 0)
        assertClose(BigMath.ln(BigDecimal("1.5")), value, 45, "value ln(9/2) - ln 3")
        // s'(2) = 1, s'(0) = 1, s'(-1) = 1/4: (2/9 - 1/3, 2/9, 1/18).
        val third = BigDecimal.ONE.divide(BigDecimal(3), java.math.MathContext(60))
        assertClose(BigDecimal(2).divide(BigDecimal(9), java.math.MathContext(60)).subtract(third), gradient[0], 45, "gradient at the target")
        assertClose(BigDecimal(2).divide(BigDecimal(9), java.math.MathContext(60)), gradient[1], 45, "gradient at 0")
        assertClose(BigDecimal.ONE.divide(BigDecimal(18), java.math.MathContext(60)), gradient[2], 45, "gradient at -1")
    }
}
