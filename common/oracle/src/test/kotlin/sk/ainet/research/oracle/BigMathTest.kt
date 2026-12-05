package sk.ainet.research.oracle

import java.math.BigDecimal
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class BigMathTest {

    private fun assertDigits(expected: String, actual: BigDecimal, digits: Int = 48) {
        val want = BigDecimal(expected)
        val error = want.subtract(actual).abs()
        assertTrue(error <= want.abs().scaleByPowerOfTen(-digits), "expected $expected, got $actual (error $error)")
    }

    // Reference digits: well-known constants, 50 digits.
    private val e = "2.7182818284590452353602874713526624977572470936999"
    private val ln2 = "0.69314718055994530941723212145817656807550013436026"
    private val ln10 = "2.3025850929940456840179914546843642076011014886288"

    @Test
    fun exp_of_one_and_of_larger_arguments() {
        assertDigits(e, BigMath.exp(BigDecimal.ONE))
        assertEquals(0, BigMath.exp(BigDecimal.ZERO).compareTo(BigDecimal.ONE))
        // e^10 and e^-18, from e by exact powers.
        val e10 = BigDecimal(e).pow(10, java.math.MathContext(60))
        assertDigits(e10.toPlainString(), BigMath.exp(BigDecimal.TEN), digits = 45)
        val e18 = BigDecimal(e).pow(18, java.math.MathContext(60))
        assertDigits(BigDecimal.ONE.divide(e18, java.math.MathContext(60)).toString(), BigMath.exp(BigDecimal(-18)), digits = 45)
    }

    @Test
    fun ln_inverts_exp() {
        assertDigits(ln2, BigMath.ln(BigDecimal(2)))
        assertDigits(ln10, BigMath.ln(BigDecimal.TEN))
        for (x in listOf("0.001", "0.5", "3", "17.25", "250")) {
            assertDigits(x, BigMath.exp(BigMath.ln(BigDecimal(x))), digits = 46)
        }
    }

    @Test
    fun log1p_and_expm1_keep_a_tiny_argument() {
        // ln(1 + x) = x − x²/2 + x³/3 − …, e^x − 1 = x + x²/2 + x³/6 + … for x = 1e-20: three terms give 60 digits.
        val x = BigDecimal("1e-20")
        val x2 = x.multiply(x)
        val x3 = x2.multiply(x)
        val three = BigDecimal(3)
        val mc = java.math.MathContext(80)
        assertDigits(x.subtract(x2.divide(BigDecimal(2))).add(x3.divide(three, mc)).toString(), BigMath.log1p(x))
        assertDigits(x.add(x2.divide(BigDecimal(2))).add(x3.divide(BigDecimal(6), mc)).toString(), BigMath.expm1(x))
        // And they agree with ln and exp where those are accurate.
        assertDigits(ln2, BigMath.log1p(BigDecimal.ONE))
        assertDigits(BigDecimal(e).subtract(BigDecimal.ONE).toString(), BigMath.expm1(BigDecimal.ONE))
        assertDigits(BigMath.ln(BigDecimal("1.25")).toString(), BigMath.log1p(BigDecimal("0.25")), digits = 46)
    }
}
